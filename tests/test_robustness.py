"""ICC, robustness and redundancy on small synthetic tables (no images needed)."""
import numpy as np
import pandas as pd
import pytest

from mmrad import config, robustness


def ratings(n=30, k=3, noise=0.3, seed=1):
    rng = np.random.default_rng(seed)
    subjects = rng.normal(0, 1, (n, 1))
    bias = np.linspace(0, 0.2, k)
    return subjects + bias + rng.normal(0, noise, (n, k))


@pytest.mark.parametrize("kind", ["ICC1", "ICC2", "ICC3"])
def test_icc_matches_pingouin(kind):
    pg = pytest.importorskip("pingouin")
    x = ratings()
    n, k = x.shape
    long = pd.DataFrame({"subject": np.repeat(np.arange(n), k), "rater": np.tile(np.arange(k), n),
                         "value": x.ravel()})
    names = {"ICC1": ["ICC1", "ICC(1,1)"], "ICC2": ["ICC2", "ICC(A,1)"], "ICC3": ["ICC3", "ICC(C,1)"]}
    table = pg.intraclass_corr(long, "subject", "rater", "value").set_index("Type")
    ref = table.loc[next(name for name in names[kind] if name in table.index)]  # names differ between versions
    value, low, high = robustness.icc(x, kind)
    assert value == pytest.approx(ref["ICC"], abs=1e-9)
    assert (low, high) == pytest.approx(tuple(ref["CI95"]), abs=0.01)  # pingouin rounds the CI to 2 decimals


def test_icc_edge_cases():
    x = ratings(noise=0.0)[:, :1].repeat(3, axis=1)
    value, low, _high = robustness.icc(x + 0.0)
    assert value == pytest.approx(1.0) or np.isnan(value)  # perfect agreement (no error variance)
    assert np.isnan(robustness.icc(np.ones((10, 3)))[0])    # no variance between subjects
    assert np.isnan(robustness.icc(ratings(n=2))[0])        # too few subjects
    assert robustness.icc(ratings(noise=0.05))[1] > robustness.icc(ratings(noise=1.0))[1]


def synthetic_tables(n=40, seed=2):
    """Original and perturbed feature tables: 'stable' barely changes, 'unstable' changes a lot,
    'stable_copy' is almost the same as 'stable' (redundant)."""
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 1, n)
    other = rng.normal(0, 1, n)

    def table(perturbation, scale):
        return pd.DataFrame({
            "exam": [f"Myel_{i:03d}" for i in range(n)], "patient": [f"Myel_{i:03d}" for i in range(n)],
            "reconstruction": "VMI40", "roi": "healthy_bone", "roi_id": 0, "perturbation": perturbation,
            "firstorder_Stable": base + scale * 0.02 * rng.normal(0, 1, n),
            "firstorder_StableCopy": 2 * base + 1 + scale * 0.02 * rng.normal(0, 1, n),
            "glcm_Other": other + scale * 0.05 * rng.normal(0, 1, n),
            "glcm_Unstable": rng.normal(0, 1, n),
        })

    original = table("none", 0).drop(columns="perturbation")
    perturbed = pd.concat([table(p, 1) for p in ("erode_1voxel", "dilate_1voxel", "resample_0.8mm",
                                                   "resample_1.5mm")], ignore_index=True)
    return original, perturbed


def test_robust_and_redundant_features():
    original, perturbed = synthetic_tables()
    groups = {"mask": ["erode_1voxel", "dilate_1voxel"], "resampling": ["resample_0.8mm", "resample_1.5mm"]}
    icc_table = robustness.compute_icc(original, perturbed, groups)
    assert set(icc_table["group"]) == {"mask", "resampling"}
    assert (icc_table["n_rois"] == 40).all()
    sel = robustness.select_features(icc_table, original, threshold=0.75, redundancy_threshold=0.9).set_index("feature")
    assert sel.loc["firstorder_Stable", "robust"] and sel.loc["glcm_Other", "robust"]
    assert not sel.loc["glcm_Unstable", "robust"]
    # exactly one of the two copies is kept, the other points to it
    copies = sel.loc[["firstorder_Stable", "firstorder_StableCopy"]]
    assert copies["selected"].sum() == 1
    assert set(copies["redundant_with"]) - {""} <= {"firstorder_Stable", "firstorder_StableCopy"}
    assert sel.loc["glcm_Other", "selected"]


def test_missing_perturbation_drops_roi():
    original, perturbed = synthetic_tables()
    perturbed = perturbed.drop(index=perturbed[(perturbed["exam"] == "Myel_000")
                                               & (perturbed["perturbation"] == "erode_1voxel")].index)
    icc_table = robustness.compute_icc(original, perturbed, {"mask": ["erode_1voxel", "dilate_1voxel"]})
    assert (icc_table["n_rois"] == 39).all()


def test_run_writes_outputs(tmp_path):
    original, perturbed = synthetic_tables()
    original.to_csv(tmp_path / "features.csv", index=False)
    perturbed.to_csv(tmp_path / "perturbations.csv", index=False)
    cfg = config.load("config.yaml")
    cfg["paths"]["output"] = str(tmp_path)
    cfg["reconstructions"] = ["VMI40"]
    summary = robustness.run(cfg)
    assert summary.loc[0, "n_robust"] == 3 and summary.loc[0, "n_selected"] == 2
    for name in ("icc.csv", "features.csv", "summary.csv", "summary_by_class.csv"):
        assert (tmp_path / "robustness" / name).exists()


def test_lesion_volume_check():
    original, perturbed = synthetic_tables()
    for table in (original, perturbed):
        table["roi"] = "lesion"
        table["shape_VoxelVolume"] = 1.0
    original["shape_VoxelVolume"] = np.arange(len(original)) * 100.0
    cfg = config.load("config.yaml")
    groups = {"mask": ["erode_1voxel", "dilate_1voxel"], "resampling": ["resample_0.8mm", "resample_1.5mm"]}
    table = robustness.lesion_volume_check(original, perturbed, groups, cfg).set_index("min_volume_mm3")
    assert table.loc[50, "n_lesions"] == 39 and table.loc[1000, "n_lesions"] == 30
    assert {"n_robust", "n_selected", "n_robust_mask", "median_icc_resampling"} <= set(table.columns)
