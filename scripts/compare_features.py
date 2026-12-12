"""Porovná výsledek pipeline s referenčním CSV (např. z původního skriptu extrakce_priznaku.py).

    python scripts/compare_features.py results/features/Myel_005_VMI40.csv priznaky_Myel_005_VMI40.csv

Řádky se párují podle (roi, číslo ROI). Vypíše největší relativní rozdíl; pod 1e-6 = shoda.
"""
import sys

import pandas as pd

ID_COLUMNS = ["exam", "patient", "reconstruction", "roi", "roi_id", "lesion_id"]


def load(path):
    table = pd.read_csv(path)
    if "lesion_id" in table.columns and "roi_id" not in table.columns:
        table = table.rename(columns={"lesion_id": "roi_id"})
    return table.set_index(["roi", "roi_id"])


def main(new_path, ref_path):
    new, ref = load(new_path), load(ref_path)
    common_rows = ref.index.intersection(new.index)
    missing = ref.index.difference(new.index)
    features = [c for c in ref.columns if c not in ID_COLUMNS and c in new.columns]
    print(f"Společné ROI: {len(common_rows)} z {len(ref)} v referenci, společné příznaky: {len(features)}")
    if len(missing):
        print(f"V novém výsledku chybí ROI: {list(missing)}")
    a = ref.loc[common_rows, features].astype(float)
    b = new.loc[common_rows, features].astype(float)
    rel = ((a - b).abs() / a.abs().clip(lower=1e-9)).max()
    worst = rel.max()
    print(f"Největší relativní rozdíl: {worst:.2e} ({rel.idxmax()})")
    print("SHODA" if worst < 1e-6 and not len(missing) else "ROZDÍL – pošli výpis Claudovi")
    return 0 if worst < 1e-6 else 1


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], sys.argv[2]))
