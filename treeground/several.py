from collections import defaultdict

from treeground.data import paco


def several_targets(img: paco.PacoImage) -> list[dict]:
    # targets made of several annotated masks, from the cases i1_queries leaves out: every instance of an object
    # name with two or more instances, and one part over all of those instances. Names the image does not
    # annotate exhaustively are left out, since their target would be incomplete.
    by_name: dict[str, list[paco.Obj]] = defaultdict(list)
    for o in img.objects:
        by_name[o.name].append(o)
    parts_of: dict[int, dict[str, list[paco.Part]]] = defaultdict(lambda: defaultdict(list))
    for p in img.parts:
        parts_of[p.obj_ann_id][p.part_name].append(p)
    out = []
    for name in sorted(by_name):
        insts = by_name[name]
        if len(insts) < 2 or name in img.not_exhaustive:
            continue
        out.append({"qid": f"{img.key}|objects|{name}", "kind": "objects", "object": name, "part": None,
                    "gt": tuple(o.ann_id for o in insts), "instances": len(insts), "with_target": len(insts)})
        for part_name in sorted({n for o in insts for n in parts_of[o.ann_id]}):
            if f"{name}:{part_name}" in img.not_exhaustive:
                continue
            masks = [p for o in insts for p in parts_of[o.ann_id][part_name]]
            owners = sum(1 for o in insts if parts_of[o.ann_id][part_name])
            if owners < 2:
                continue
            out.append({"qid": f"{img.key}|parts|{name}:{part_name}", "kind": "parts", "object": name,
                        "part": part_name, "gt": tuple(p.ann_id for p in masks), "instances": len(insts),
                        "with_target": owners})
    return out
