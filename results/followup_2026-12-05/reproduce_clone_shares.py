import csv
import json
import statistics
from pathlib import Path

here = Path(__file__).resolve().parent
yi = here / "yi_step0_vs_release.json"
solar = here / "solar_step0_vs_release.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))["pairs"]


def share(early, late):
    total = abs(early) + abs(late)
    return abs(late) / total if total else None


rows = []
for family, path in (("Yi", yi), ("SOLAR", solar)):
    for pair in read(path):
        for state in ("step0", "released"):
            d = pair[state]
            rows.append([family, pair["pair_id"], state, d["d1"], d["d2"], share(d["d1"], d["d2"]), None])
for pair in read(here / "growth10m_ablation.json"):
    for i, stage in enumerate(("step0", "10M")):
        early, late = (pair[arm]["signed_mean"][i] for arm in ("earlier", "later"))
        prompt_abs = share(*(pair[arm]["mean_abs"][i] for arm in ("earlier", "later")))
        rows.append(["Growth pilot", pair["source"], stage, early, late, share(early, late), prompt_abs])

columns = ["family", "pair", "checkpoint", "earlier_signed_mean", "later_signed_mean",
           "later_share_abs_signed_means", "later_share_mean_abs_per_prompt"]
with (here / "lineage_clone_shares.csv").open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(columns)
    writer.writerows(rows)

for family in ("Growth pilot", "Yi", "SOLAR"):
    subset = [r for r in rows if r[0] == family]
    for metric in (5, 6):
        pairs = [(a[metric], b[metric]) for a, b in zip(subset[::2], subset[1::2], strict=True)
                 if a[metric] is not None and b[metric] is not None]
        if pairs:
            print(family, columns[metric], len(pairs), *(statistics.median(x) for x in zip(*pairs)),
                  "down", sum(b < a for a, b in pairs))
