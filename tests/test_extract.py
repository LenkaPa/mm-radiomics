"""Feature extraction on small synthetic data (DICOM series + masks), no real data needed."""
import csv

import numpy as np
import pytest

sitk = pytest.importorskip("SimpleITK")
pytest.importorskip("pydicom")
pytest.importorskip("radiomics")

from mmrad import config, dicom, extract  # noqa: E402

UID = "1.2.3.4.5"


def make_dataset(root, exam="Myel_900"):
    """Synthetic CT 40x40x30 with a 'spine' (2 vertebrae) and two lesions, written as DICOM slices."""
    rng = np.random.default_rng(0)
    shape = (30, 40, 40)  # z, y, x
    ct = rng.normal(200, 40, shape).astype(np.int16)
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
    series_dir = root / "dicom" / exam / f"CT_{UID}"
    series_dir.mkdir(parents=True)
    writer = sitk.ImageFileWriter()
    writer.KeepOriginalImageUIDOn()
    for k in range(shape[0]):
        sl = img[:, :, k]
        sl.SetMetaData("0020|0032", "\\".join(map(str, img.TransformIndexToPhysicalPoint((0, 0, k)))))
        sl.SetMetaData("0020|0037", "1\\0\\0\\0\\1\\0")
        sl.SetMetaData("0020|000e", UID)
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

    table = root / "series.tsv"
    with open(table, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["Patient ID", dicom.SERIES_COLUMNS["VMI40"]])
        w.writerow([exam, UID])
    return table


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
