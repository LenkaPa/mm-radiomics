"""Feature extraction on small synthetic data (DICOM series + masks), no real data needed."""
import csv
import shutil

import numpy as np
import pytest

sitk = pytest.importorskip("SimpleITK")
pytest.importorskip("pydicom")
pytest.importorskip("radiomics")

from mmrad import config, dicom, extract, inventory, robustness  # noqa: E402

UID = "1.2.3.4.5"


def make_dataset(root, exams=("Myel_900",)):
    """Synthetic CT 40x40x30 with a 'spine' (2 vertebrae) and two lesions, written as DICOM slices.
    Each exam gets a different intensity and noise level and its own series UID."""
    rows = []
    for i, exam in enumerate(exams):
        uid = UID if i == 0 else f"{UID}.{i}"
        write_exam(root, exam, uid, seed=i)
        rows.append([exam, uid])
    table = root / "series.tsv"
    with open(table, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["Patient ID", dicom.SERIES_COLUMNS["VMI40"]])
        w.writerows(rows)
    return table


def write_exam(root, exam, uid, seed=0):
    rng = np.random.default_rng(seed)
    shape = (30, 40, 40)  # z, y, x
    ct = rng.normal(200 + 30 * seed, 40 + 10 * seed, shape).astype(np.int16)
    spine = np.zeros(shape, np.uint16)
    spine[3:15, 10:30, 10:30] = 20
    spine[15:27, 10:30, 10:30] = 21
    lesions = np.zeros(shape, np.uint16)
    lesions[6:11, 15:21, 15:21] = 1
    lesions[18:24, 18:25, 14:20] = 2
    ct[lesions > 0] -= 120

    img = sitk.GetImageFromArray(ct)
    img.SetSpacing((0.7, 0.7, 0.6))
    img.SetOrigin((-10.0, -20.0, 100.0))
    series_dir = root / "dicom" / exam / f"CT_{uid}"
    series_dir.mkdir(parents=True)
    writer = sitk.ImageFileWriter()
    writer.KeepOriginalImageUIDOn()
    for k in range(shape[0]):
        sl = img[:, :, k]
        sl.SetMetaData("0020|0032", "\\".join(map(str, img.TransformIndexToPhysicalPoint((0, 0, k)))))
        sl.SetMetaData("0020|0037", "1\\0\\0\\0\\1\\0")
        sl.SetMetaData("0020|000e", uid)
        sl.SetMetaData("0008|0060", "CT")
        writer.SetFileName(str(series_dir / f"1-{k + 1:03d}.dcm"))
        writer.Execute(sl)
    # broken iCloud duplicate, must be skipped
    (series_dir / "1-001 2.dcm").write_bytes(b"broken")

    mask_dir = root / "masks" / exam
    mask_dir.mkdir(parents=True)
    for name, arr in (("spine", spine), ("lesions", lesions)):
        m = sitk.GetImageFromArray(arr)
        m.CopyInformation(img)
        sitk.WriteImage(m, str(mask_dir / f"{exam}_{name}_segmentation.nii.gz"))


def test_icloud_duplicates_recognised():
    assert dicom.is_icloud_duplicate("1-001 2.dcm")
    assert dicom.is_icloud_duplicate("1-001 3")
    assert not dicom.is_icloud_duplicate("1-001.dcm")


def test_extract_end_to_end(tmp_path):
    table = make_dataset(tmp_path)
    cfg = config.load("config.yaml")
    cfg["paths"].update(images=str(tmp_path / "dicom"), masks=str(tmp_path / "masks"),
                        series_table=str(table), output=str(tmp_path / "results"))
    cfg["reconstructions"] = ["VMI40"]
    cfg["extraction"]["per_vertebra"] = True
    cfg["robustness"]["extract_perturbations"] = False

    assert extract.run(cfg) == []
    out = tmp_path / "results" / "features" / "Myel_900_VMI40.csv"
    with open(out, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [(r["roi"], r["roi_id"]) for r in rows] == [
        ("lesion", "1"), ("lesion", "2"), ("healthy_bone", "0"), ("vertebra", "20"), ("vertebra", "21")]
    assert float(rows[0]["firstorder_Mean"]) < float(rows[2]["firstorder_Mean"])  # lesion is darker
    assert (tmp_path / "results" / "features.csv").exists()

    # second run recomputes nothing
    mtime = out.stat().st_mtime
    extract.run(cfg)
    assert out.stat().st_mtime == mtime


def config_for(tmp_path, table):
    cfg = config.load("config.yaml")
    cfg["paths"].update(images=str(tmp_path / "dicom"), masks=str(tmp_path / "masks"),
                        series_table=str(table), output=str(tmp_path / "results"),
                        clinical=str(tmp_path / "none.tsv"), fnb_table=str(tmp_path / "none.xlsx"))
    cfg["reconstructions"] = ["VMI40"]
    return cfg


def test_perturbations_and_robustness(tmp_path):
    exams = ["Myel_900", "Myel_901", "Myel_902", "Myel_903"]
    cfg = config_for(tmp_path, make_dataset(tmp_path, exams))
    results = tmp_path / "results"

    # features first (as on the server), then the perturbations in a second run with 2 workers
    cfg["robustness"]["extract_perturbations"] = False
    assert extract.run(cfg) == []
    original = {e: (results / "features" / f"{e}_VMI40.csv").stat().st_mtime for e in exams}
    cfg["robustness"]["extract_perturbations"] = True
    cfg["extraction"]["workers"] = 2
    assert extract.run(cfg) == []
    assert {e: (results / "features" / f"{e}_VMI40.csv").stat().st_mtime for e in exams} == original

    import pandas as pd

    pert = pd.read_csv(results / "perturbations.csv")
    assert set(pert["perturbation"]) == {"erode_1voxel", "dilate_1voxel", "resample_0.8mm", "resample_1.5mm"}
    assert len(pert) == 4 * 3 * len(exams)  # 4 perturbations x (2 lesions + healthy bone) x exams
    orig = pd.read_csv(results / "features.csv").set_index(["exam", "roi", "roi_id"])
    p = pert.set_index(["exam", "roi", "roi_id", "perturbation"])
    key = ("Myel_900", "healthy_bone", 0)
    assert p.loc[(*key, "erode_1voxel"), "shape_VoxelVolume"] < orig.loc[key, "shape_VoxelVolume"]
    assert p.loc[(*key, "dilate_1voxel"), "shape_VoxelVolume"] > orig.loc[key, "shape_VoxelVolume"]

    summary = robustness.run(cfg).set_index("roi")
    assert set(summary.index) == {"lesion", "healthy_bone"}
    assert summary.loc["lesion", "n_features"] == 107
    icc = pd.read_csv(results / "robustness" / "icc.csv")
    mean = icc[(icc["feature"] == "firstorder_Mean") & (icc["roi"] == "healthy_bone")]
    assert (mean["icc"] > 0.9).all()  # mean intensity differs between exams much more than between versions


def test_inventory(tmp_path):
    cfg = config_for(tmp_path, make_dataset(tmp_path, ["Myel_900", "Myel_901"]))
    (tmp_path / "masks" / "Myel_902").mkdir()
    for name in ("spine", "lesions"):  # exam with masks but without an image series
        shutil.copy(tmp_path / "masks" / "Myel_900" / f"Myel_900_{name}_segmentation.nii.gz",
                    tmp_path / "masks" / "Myel_902" / f"Myel_902_{name}_segmentation.nii.gz")
    inventory.run(cfg, check_only=True)
    with open(tmp_path / "results" / "inventory.csv", encoding="utf-8") as f:
        rows = {r["exam"]: r for r in csv.DictReader(f)}
    ok = rows["Myel_900"]
    assert ok["status"] == "ok" and ok["series_found"] == "True"
    assert ok["n_slices"] == "30" and ok["slice_spacing_mm"] == "0.6" and ok["missing_slices"] == "False"
    assert ok["axes_match"] == "True" and float(ok["mask_inside_image_pct"]) == 100
    assert ok["n_lesions"] == "2" and ok["n_lesions_extracted"] == "2"
    assert rows["Myel_902"]["status"] == "error" and "UID missing" in rows["Myel_902"]["warnings"]
