import torch

OPS = ("stop", "join", "sub")


def rewards(M: torch.Tensor, g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    a, t, G = M.sum(1), M @ g, g.sum()
    C, D = M @ M.T, (M * g) @ M.T

    def iou(inter, area):
        return inter / (area + G - inter).clamp(min=1)
    return (iou(t, a), iou(t[:, None] + t[None] - D, a[:, None] + a[None] - C),
            iou(t[:, None] - D, a[:, None] - C))


def brute_iou(x: torch.Tensor, g: torch.Tensor) -> float:
    u = float(((x + g) > 0).sum())
    return float((x * g).sum()) / u if u else 0.0


def policy(z1, z2, z3):
    n = len(z1)
    off = torch.eye(n, dtype=torch.bool)
    return z1.softmax(0), z2.softmax(1), z3.masked_fill(off[:, None], float("-inf")).softmax(2)


def values(p1, p2, p3, rs, rj, rd):
    Q = torch.stack([rs, (p3[:, 0] * rj).sum(1), (p3[:, 1] * rd).sum(1)], 1)
    V = (p2 * Q).sum(1)
    return Q, V, (p1 * V).sum()


def main() -> None:
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float64)
    for trial in range(20):
        n, P = 6, 40
        M, g = (torch.rand(n, P) < 0.4).double(), (torch.rand(P) < 0.4).double()
        rs, rj, rd = rewards(M, g)
        for i in range(n):
            assert abs(rs[i] - brute_iou(M[i], g)) < 1e-12
            for j in range(n):
                assert abs(rj[i, j] - brute_iou(torch.maximum(M[i], M[j]), g)) < 1e-12
                assert abs(rd[i, j] - brute_iou(M[i] * (1 - M[j]), g)) < 1e-12
        z1 = torch.randn(n, requires_grad=True)
        z2 = torch.randn(n, 3, requires_grad=True)
        z3 = torch.randn(n, 2, n, requires_grad=True)
        p1, p2, p3 = policy(z1, z2, z3)
        Q, V, J = values(p1, p2, p3, rs, rj, rd)
        R2 = torch.stack([rj, rd], 1)
        enum = sum(p1[i] * p2[i, 0] * rs[i] for i in range(n)) + sum(
            p1[i] * p2[i, o + 1] * p3[i, o, j] * R2[i, o, j] for i in range(n) for o in range(2) for j in range(n)
            if j != i)
        assert abs(J - enum) < 1e-12
        J.backward()
        g1 = p1 * (V - J)
        g2 = p1[:, None] * p2 * (Q - V[:, None])
        g3 = p1[:, None, None] * p2[:, 1:, None] * p3 * (R2 - Q[:, 1:, None])
        assert torch.allclose(z1.grad, g1, atol=1e-12) and torch.allclose(z2.grad, g2, atol=1e-12)
        assert torch.allclose(z3.grad, g3, atol=1e-12)
        with torch.no_grad():
            K = 200000
            i = torch.multinomial(p1, K, replacement=True)
            o = torch.multinomial(p2[i], 1)[:, 0]
            j = torch.multinomial(p3[i, (o - 1).clamp(min=0)], 1)[:, 0]
            r = torch.where(o == 0, rs[i], R2[i, (o - 1).clamp(min=0), j])
            est = torch.zeros(n).index_add_(0, i, r - 0.3) / K - p1 * (r - 0.3).mean()
            assert (est - g1).abs().max() < 0.01, (trial, (est - g1).abs().max())
    print("closed-form rewards, exact objective, exact gradients and the sampled estimator agree on 20 random cases")


if __name__ == "__main__":
    main()
