"""Compare a pipeline result with a reference CSV (e.g. from an earlier standalone extraction).

    python scripts/compare_features.py results/features/Myel_005_VMI40.csv reference_Myel_005_VMI40.csv

Rows are matched by (roi, roi id). Prints the largest relative difference; below 1e-6 = match.
"""
import sys

import pandas as pd

ID_COLUMNS = ["exam", "patient", "reconstruction", "roi", "roi_id", "lesion_id"]


def load(path):
    """Read a feature CSV indexed by (roi, roi_id); accepts the older column name lesion_id."""
    table = pd.read_csv(path)
    if "lesion_id" in table.columns and "roi_id" not in table.columns:
        table = table.rename(columns={"lesion_id": "roi_id"})
    return table.set_index(["roi", "roi_id"])


def main(new_path, ref_path):
    """Print matched ROIs, missing ROIs and the largest relative difference; return 0 on a match."""
    new, ref = load(new_path), load(ref_path)
    common_rows = ref.index.intersection(new.index)
    missing = ref.index.difference(new.index)
    features = [c for c in ref.columns if c not in ID_COLUMNS and c in new.columns]
    print(f"Common ROIs: {len(common_rows)} of {len(ref)} in reference, common features: {len(features)}")
    if len(missing):
        print(f"ROIs missing in the new result: {list(missing)}")
    a = ref.loc[common_rows, features].astype(float)
    b = new.loc[common_rows, features].astype(float)
    rel = ((a - b).abs() / a.abs().clip(lower=1e-9)).max()
    worst = rel.max()
    print(f"Largest relative difference: {worst:.2e} ({rel.idxmax()})")
    print("MATCH" if worst < 1e-6 and not len(missing) else "DIFFERENCE")
    return 0 if worst < 1e-6 else 1


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], sys.argv[2]))
