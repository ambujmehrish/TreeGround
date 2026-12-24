import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from treeground.sampling import StepTarget
from treeground.selector import TEMPERATURE, Head
from treeground.tree import Tree

# D52: entailment-cone read-out. Nodes and the <SEL> state become points x = n(rho) * u with a unit direction u and
# a radial distance rho >= r_min from the origin; a node is selected when it lies inside the query point's cone
# (Ganea et al. 2018): exterior angle at the query <= half aperture of the query. "lorentz" is the hyperboloid of
# fixed curvature -1 (n = sinh, angles as in MERU, treeground/hyperbolic.py); "euclid" is its zero-curvature limit
# (n = identity, Euclidean angles). Both use the aperture asin(2K / n(rho)), so the arms differ by curvature alone.
# r_min keeps every aperture at or below max_half_angle, so no cone degenerates into a half-space. The logit is (aperture - exterior angle) * scale: zero
# on the cone boundary. Points are stored by their space components; the geometry runs in float64.

KINDS = ("lorentz", "euclid")
EPS = 1e-12
ACOS_EPS = 1e-7


def min_radius(kind: str, k: float, max_half_angle: float) -> float:
    norm = 2 * k / math.sin(max_half_angle)
    return math.asinh(norm) if kind == "lorentz" else norm


class ConeHead(nn.Module):
    def __init__(self, d_node: int, d_query: int, kind: str, k: float, max_half_angle: float, max_radius: float,
                 scale_init: float = 1.0 / TEMPERATURE, d_out: int = 256):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"unknown cone geometry {kind!r}")
        if not 0 < max_half_angle < math.pi / 2:
            raise ValueError("max_half_angle must lie in (0, pi / 2)")
        self.kind, self.k = kind, float(k)
        self.r_min, self.r_max = min_radius(kind, self.k, max_half_angle), float(max_radius)
        if self.r_max <= self.r_min:
            raise ValueError(f"max_radius {self.r_max} must exceed the minimum cone radius {self.r_min:.4f}")
        self.g = Head(d_node, d_out=d_out + 1)
        self.f = Head(d_query, d_out=d_out + 1)
        self.log_scale = nn.Parameter(torch.tensor(math.log(scale_init)))

    def points(self, out: torch.Tensor) -> torch.Tensor:
        out = out.double()
        rho = (self.r_min + F.softplus(out[..., -1])).clamp(max=self.r_max)
        norm = torch.sinh(rho) if self.kind == "lorentz" else rho
        return F.normalize(out[..., :-1], dim=-1) * norm[..., None]

    def nodes(self, z: torch.Tensor) -> torch.Tensor:
        return self.points(self.g(z.float()))

    def queries(self, h: torch.Tensor) -> torch.Tensor:
        return self.points(self.f(h.float()))

    def radius(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.double().norm(dim=-1)
        return torch.asinh(norm) if self.kind == "lorentz" else norm

    def aperture(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.double().norm(dim=-1).clamp_min(EPS)
        return torch.asin((2 * self.k / norm).clamp(max=1 - ACOS_EPS))

    def exterior(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # (m, n) angle at x[i] between the geodesic to y[j] and the ray from the origin through x[i]
        x, y = x.double(), y.double()
        xn = x.norm(dim=-1).clamp_min(EPS)[:, None]
        dot = x @ y.T
        if self.kind == "lorentz":
            xt, yt = torch.sqrt(1 + xn * xn), torch.sqrt(1 + (y * y).sum(-1))[None, :]
            cxy = dot - xt * yt
            cos = (yt + cxy * xt) / (xn * torch.sqrt((cxy * cxy - 1).clamp_min(EPS)))
        else:
            gap = torch.sqrt((xn * xn + (y * y).sum(-1)[None, :] - 2 * dot).clamp_min(EPS))
            cos = (dot - xn * xn) / (xn * gap)
        return torch.acos(cos.clamp(-1 + ACOS_EPS, 1 - ACOS_EPS))

    def margins(self, q: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        return self.aperture(q)[:, None] - self.exterior(q, e)

    def scores(self, q: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        return (self.margins(q, e) * self.log_scale.double().exp().clamp(max=100.0)).float()


def nested(logits: torch.Tensor, anc: torch.Tensor) -> torch.Tensor:
    # logits (S, n), anc (n, n) bool with anc[v, u]: u is a strict ancestor of v. A node whose ancestor is inside
    # the cone (logit > 0) gives way to it: its logit drops to at most minus the best ancestor logit.
    if not anc.any():
        return logits
    up = logits[:, None, :].masked_fill(~anc[None], float("-inf")).amax(-1)
    return torch.where(up > 0, torch.minimum(logits, -up), logits)


def exempt_descendants(st: StepTarget, tree: Tree) -> StepTarget:
    # under the nested rule the descendants of a positive are no negatives of that step
    if not len(st.pos):
        return st
    sub = np.concatenate([tree.strict_descendants(int(p)) for p in st.pos])
    return StepTarget(st.pos, np.setdiff1d(np.union1d(st.ignore, sub), st.pos).astype(np.int64))


def level_terms(head: ConeHead, states: torch.Tensor, path: tuple[int, ...], tree: Tree, cone_margin: float,
                radius_margin: float) -> list[torch.Tensor]:
    # annotated object -> part steps of a chain query whose part node descends from its object node (so the part is
    # exempt as a negative of the object step): the part lies inside the object's cone by cone_margin (radians) and
    # farther from the origin than the object by radius_margin
    pairs = [(u, v) for u, v in zip(path[:-1], path[1:]) if tree.is_strict_descendant(int(v), int(u))]
    if not pairs:
        return []
    e = head.nodes(states)
    idx = torch.as_tensor(pairs, device=e.device, dtype=torch.long)
    upper, lower = e[idx[:, 0]], e[idx[:, 1]]
    inside = F.relu(cone_margin - head.margins(upper, lower).diagonal())
    farther = F.relu(radius_margin - (head.radius(lower) - head.radius(upper)))
    return [(inside + farther).mean().float()]
