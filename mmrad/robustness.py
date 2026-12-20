"""Step 3 (RQ1): robustness of the features to perturbations, removal of redundant features and
comparison of the reconstructions.

Input: results/features.csv (original ROIs) and results/perturbations.csv (the same ROIs with eroded /
dilated masks and other resampling voxel sizes), both written by the extraction step.

For each reconstruction, ROI type (lesion, healthy_bone, vertebra) and feature, the ICC is computed
separately for two groups of measurements: the mask group (original, eroded, dilated) and the
resampling group (original and the other voxel sizes). The ROIs are the subjects and the versions are
the repeated measurements. A feature is robust when the lower bound of the confidence interval of the
ICC reaches the threshold in both groups. Among the robust features, redundant ones are removed: going
from the most robust feature down, a feature is kept only if its absolute Spearman correlation with all
kept features is at most the redundancy threshold.

Outputs in results/robustness/:
  icc.csv               one row per reconstruction x ROI type x group x feature
  features.csv          one row per reconstruction x ROI type x feature: ICC of both groups, robust, selected
  summary.csv           number of robust and selected features per reconstruction and ROI type
  summary_by_class.csv  the same per feature class (firstorder, glcm, ...)
  lesion_volume.csv     lesions only: robust features when only lesions above a minimum volume are used
"""
from pathlib import Path

import numpy as np

from mmrad import extract

KEY_COLUMNS = ["exam", "reconstruction", "roi", "roi_id"]
META_COLUMNS = ["exam", "patient", "reconstruction", "roi", "roi_id", "perturbation"]


# --- intraclass correlation -----------------------------------------------------------------------

def icc(data, icc_type="ICC2", confidence=0.95):
    """Single-measurement ICC with its confidence interval (Shrout and Fleiss; McGraw and Wong).

    data: array (n subjects x k measurements) without missing values.
    icc_type: ICC1 (one-way random), ICC2 (two-way random, absolute agreement) or
              ICC3 (two-way mixed, consistency).
    Returns (icc, ci_low, ci_high); NaN when it cannot be computed (n < 3 or no variance)."""
    from scipy.stats import f as f_dist

    x = np.asarray(data, dtype=float)
    n, k = x.shape
    if n < 3 or k < 2 or not np.isfinite(x).all():
        return np.nan, np.nan, np.nan
    grand = x.mean()
    ss_total = ((x - grand) ** 2).sum()
    ss_rows = k * ((x.mean(axis=1) - grand) ** 2).sum()
    ss_cols = n * ((x.mean(axis=0) - grand) ** 2).sum()
    ss_err = ss_total - ss_rows - ss_cols
    msr = ss_rows / (n - 1)
    msc = ss_cols / (k - 1)
    mse = ss_err / ((n - 1) * (k - 1))
    msw = (ss_cols + ss_err) / (n * (k - 1))
    alpha = 1 - confidence

    with np.errstate(divide="ignore", invalid="ignore"):
        if icc_type == "ICC1":
            value = (msr - msw) / (msr + (k - 1) * msw)
            f_value = msr / msw
            f_low = f_value / f_dist.ppf(1 - alpha / 2, n - 1, n * (k - 1))
            f_high = f_value * f_dist.ppf(1 - alpha / 2, n * (k - 1), n - 1)
            low = (f_low - 1) / (f_low + (k - 1))
            high = (f_high - 1) / (f_high + (k - 1))
        elif icc_type == "ICC2":
            value = (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
            f_cols = msc / mse
            vn = (k - 1) * (n - 1) * (k * value * f_cols + n * (1 + (k - 1) * value) - k * value) ** 2
            vd = (n - 1) * k ** 2 * value ** 2 * f_cols ** 2 + (n * (1 + (k - 1) * value) - k * value) ** 2
            v = vn / vd
            f_up = f_dist.ppf(1 - alpha / 2, n - 1, v)
            f_lo = f_dist.ppf(1 - alpha / 2, v, n - 1)
            low = n * (msr - f_up * mse) / (f_up * (k * msc + (k * n - k - n) * mse) + n * msr)
            high = n * (f_lo * msr - mse) / (k * msc + (k * n - k - n) * mse + n * f_lo * msr)
        elif icc_type == "ICC3":
            value = (msr - mse) / (msr + (k - 1) * mse)
            f_value = msr / mse
            f_low = f_value / f_dist.ppf(1 - alpha / 2, n - 1, (n - 1) * (k - 1))
            f_high = f_value * f_dist.ppf(1 - alpha / 2, (n - 1) * (k - 1), n - 1)
            low = (f_low - 1) / (f_low + (k - 1))
            high = (f_high - 1) / (f_high + (k - 1))
        else:
            raise ValueError(f"Unknown icc_type '{icc_type}', use ICC1, ICC2 or ICC3.")
    result = tuple(float(v) for v in (value, low, high))
    return result if all(np.isfinite(result)) else (np.nan, np.nan, np.nan)


# --- loading --------------------------------------------------------------------------------------

def load_table(path, folder):
    """Read a merged table, or merge the per-exam files when the merged table does not exist."""
    import pandas as pd

    if Path(path).exists():
        return pd.read_csv(path)
    return extract.combine(folder, path)


def feature_columns(table):
    """Names of the feature columns (everything except the identifiers)."""
    return [c for c in table.columns if c not in META_COLUMNS]


def perturbation_groups(cfg):
    """{'mask': [names], 'resampling': [names]} of the perturbations listed in config.yaml."""
    groups = {"mask": [], "resampling": []}
    for name, kind, _value in extract.perturbation_list(cfg, for_extraction=False):
        groups["mask" if kind == "mask" else "resampling"].append(name)
    return {g: names for g, names in groups.items() if names}


# --- analysis -------------------------------------------------------------------------------------

def compute_icc(original, perturbed, groups, icc_type="ICC2", confidence=0.95):
    """ICC for every reconstruction x ROI type x perturbation group x feature (long table)."""
    import pandas as pd

    features = [c for c in feature_columns(original) if c in perturbed.columns]
    original = original.assign(perturbation="none")
    rows = []
    for (recon, roi_type), orig in original.groupby(["reconstruction", "roi"], sort=True):
        pert = perturbed[(perturbed["reconstruction"] == recon) & (perturbed["roi"] == roi_type)]
        for group, names in groups.items():
            versions = ["none"] + names
            long = pd.concat([orig, pert[pert["perturbation"].isin(names)]], ignore_index=True)
            for feature in features:
                wide = long.pivot_table(index=KEY_COLUMNS, columns="perturbation", values=feature,
                                        aggfunc="first").reindex(columns=versions).dropna()
                value, low, high = icc(wide.to_numpy(), icc_type, confidence)
                rows.append({"reconstruction": recon, "roi": roi_type, "group": group, "feature": feature,
                             "feature_class": feature.split("_")[0], "n_rois": len(wide),
                             "icc": value, "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows)


def select_features(icc_table, original, threshold, redundancy_threshold):
    """Robustness and redundancy per reconstruction x ROI type x feature (wide table)."""
    import pandas as pd

    wide = icc_table.pivot_table(index=["reconstruction", "roi", "feature", "feature_class"], columns="group",
                                 values=["icc", "ci_low", "n_rois"], aggfunc="first")
    wide.columns = [f"{value}_{group}" for value, group in wide.columns]
    wide = wide.reset_index()
    low_columns = [c for c in wide.columns if c.startswith("ci_low_")]
    wide["ci_low_min"] = wide[low_columns].min(axis=1, skipna=False)
    wide["robust"] = wide["ci_low_min"] >= threshold
    wide["selected"] = False
    wide["redundant_with"] = ""

    for (recon, roi_type), part in wide.groupby(["reconstruction", "roi"]):
        robust = part[part["robust"]].sort_values("ci_low_min", ascending=False)
        values = original[(original["reconstruction"] == recon) & (original["roi"] == roi_type)]
        corr = values[robust["feature"].tolist()].corr(method="spearman").abs()
        kept = []
        for idx, feature in zip(robust.index, robust["feature"]):
            similar = [k for k in kept if corr.loc[feature, k] > redundancy_threshold]
            if similar:
                wide.loc[idx, "redundant_with"] = similar[0]
            else:
                kept.append(feature)
                wide.loc[idx, "selected"] = True
    return wide


def lesion_volume_check(original, perturbed, groups, cfg, volume_column="shape_VoxelVolume"):
    """Number of robust lesion features when only lesions with at least the given volume (mm3, of the
    original ROI) are used, for each threshold in robustness.lesion_volume_check_mm3."""
    import pandas as pd

    rob = cfg["robustness"]
    thresholds = rob.get("lesion_volume_check_mm3", [50, 200, 500, 1000]) or []
    lesions = original[original["roi"] == "lesion"]
    if not thresholds or lesions.empty or volume_column not in lesions.columns:
        return None
    rows = []
    for minimum in thresholds:
        kept = lesions[lesions[volume_column] >= minimum]
        keys = kept.set_index(KEY_COLUMNS).index
        pert = perturbed[perturbed["roi"] == "lesion"]
        pert = pert[pert.set_index(KEY_COLUMNS).index.isin(keys)]
        if len(kept) < 3:
            continue
        icc_table = compute_icc(kept, pert, groups, rob["icc_type"], rob.get("confidence", 0.95))
        sel = select_features(icc_table, kept, rob["icc_threshold"], rob["redundancy_threshold"])
        for recon, part in sel.groupby("reconstruction"):
            row = {"min_volume_mm3": minimum, "reconstruction": recon,
                   "n_lesions": int((kept["reconstruction"] == recon).sum()),
                   "n_robust": int(part["robust"].sum()), "n_selected": int(part["selected"].sum())}
            for group in groups:
                row[f"n_robust_{group}"] = int((part[f"ci_low_{group}"] >= rob["icc_threshold"]).sum())
                row[f"median_icc_{group}"] = float(part[f"icc_{group}"].median())
            rows.append(row)
    return pd.DataFrame(rows)


def run(cfg):
    """Pipeline step: ICC, robust and non-redundant features, summary per reconstruction."""
    paths = cfg["paths"]
    rob = cfg["robustness"]
    out_root = Path(paths["output"])
    out = out_root / "robustness"
    out.mkdir(parents=True, exist_ok=True)

    original = load_table(out_root / "features.csv", out_root / "features")
    perturbed = load_table(out_root / "perturbations.csv", out_root / "perturbations")
    if original is None or perturbed is None:
        raise SystemExit("Features or perturbations are missing: run `python run.py --step extract` first.")
    original = original[original["reconstruction"].isin(cfg["reconstructions"])]
    perturbed = perturbed[perturbed["reconstruction"].isin(cfg["reconstructions"])]

    groups = perturbation_groups(cfg)
    threshold = rob["icc_threshold"]
    confidence = rob.get("confidence", 0.95)
    print(f"ICC {rob['icc_type']}, robust = lower bound of the {confidence:.0%} CI >= {threshold} in groups: "
          + ", ".join(f"{g} (none + {', '.join(n)})" for g, n in groups.items()))

    icc_table = compute_icc(original, perturbed, groups, rob["icc_type"], confidence)
    icc_table.to_csv(out / "icc.csv", index=False)

    selection = select_features(icc_table, original, threshold, rob["redundancy_threshold"])
    selection.to_csv(out / "features.csv", index=False)

    for group in groups:
        selection[f"robust_{group}"] = selection[f"ci_low_{group}"] >= threshold
    counts = {"n_features": ("feature", "size"), "n_robust": ("robust", "sum"), "n_selected": ("selected", "sum")}
    counts.update({f"n_robust_{g}": (f"robust_{g}", "sum") for g in groups})
    counts.update({f"median_icc_{g}": (f"icc_{g}", "median") for g in groups})
    summary = selection.groupby(["reconstruction", "roi"]).agg(**counts).reset_index()
    summary.to_csv(out / "summary.csv", index=False)
    by_class = selection.groupby(["reconstruction", "roi", "feature_class"]).agg(
        n_features=("feature", "size"), n_robust=("robust", "sum"), n_selected=("selected", "sum")).reset_index()
    by_class.to_csv(out / "summary_by_class.csv", index=False)

    print(summary.to_string(index=False))

    volume_table = lesion_volume_check(original, perturbed, groups, cfg)
    if volume_table is not None and not volume_table.empty:
        volume_table.to_csv(out / "lesion_volume.csv", index=False)
        print("\nLesions above a minimum volume only:")
        print(volume_table[["min_volume_mm3", "reconstruction", "n_lesions", "n_robust", "n_selected"]
                           + [c for c in volume_table.columns if c.startswith("n_robust_")]].to_string(index=False))
    print(f"Results: {out}")
    return summary
