"""Recompute selected paper numbers from the pinned public summary JSONs (Python 3.10+)."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import correlation


def classify(pair, single_floor, joint_floor):
    early = abs(pair["child_clone_1"]["d"])
    late = abs(pair["child_clone_2"]["d"])
    joint = pair["child_joint"]["d"]
    if max(early, late) <= single_floor and abs(joint) <= joint_floor:
        return "inactive"
    extra = joint - pair["child_clone_1"]["d"] - pair["child_clone_2"]["d"]
    directed = extra if joint >= 0 else -extra
    if directed > max(.03, .25*abs(joint)) and max(early, late) < .70*abs(joint):
        return "backup"
    other = pair["other_class_d"]
    other_early, other_late = abs(other["clone_1"]), abs(other["clone_2"])
    cross = ((early > max(single_floor, 2*late) and other_late > max(single_floor, 2*other_early))
             or (late > max(single_floor, 2*early) and other_early > max(single_floor, 2*other_late)))
    small = min(early, late) <= single_floor or min(early, late) < .20*max(early, late)
    sufficient = abs(joint) <= joint_floor or max(early, late) >= .70*abs(joint)
    if small and sufficient and not cross:
        return "early" if early > late else "late"
    return "non-unilateral"


def main(root):
    counts_by_family = {}
    ratios = []
    for family in ["yi", "solar"]:
        file = root / "results" / f"midblock_{family}" / f"WYNIK_MIDBLOCK_{family.upper()}.json"
        data = json.loads(file.read_text(encoding="utf-8"))
        floors = data["thresholds"]
        counts = Counter()
        for pair in data["pairs"]:
            counts[classify(pair, floors["tau_single"], floors["tau_joint"])] += 1
            early = pair["child_clone_1"]
            if abs(early["a"]) < .005 and abs(early["d"]) < .0005:
                ratios.append(abs(pair["parent_test"]["a"]/early["a"]))
        counts_by_family[family] = dict(counts)
    matched_file = root / "results/controls_a3/WYNIK_NORMMATCHED_SHARED.json"
    cells = json.loads(matched_file.read_text(encoding="utf-8"))["cells"]
    r = {}
    for kind in ["exact", "ctrl"]:
        r[kind] = correlation([c[f"g_par_{kind}"] for c in cells],
                              [c[f"g_chi_{kind}"] for c in cells])
    deviations = {k: max(abs(c[f"{k}_rat_{side}"]-1) for c in cells for side in ["par", "chi"])
                  for k in ["a", "n"]}
    report = {"families": counts_by_family, "small_early_writes_and_effects":len(ratios),
              "parent_to_early_write_range":[min(ratios),max(ratios)],
              "n_matched_cells":len(cells), "correlations":r,
              "aggregate_match_max_deviation":deviations}
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("public_checkout",type=Path)
    main(parser.parse_args().public_checkout)
