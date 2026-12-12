"""Finding and reading DICOM series (VMI 40 keV, calcium suppression)."""
import csv
import os
import re

import numpy as np

# reconstruction name in config.yaml -> column of the TCIA table (Table_of_image_data_description.tsv)
SERIES_COLUMNS = {
    "conventional": "Conventional CT Series Instance UID",
    "VMI40": "MonoE 40keV[HU] Series Instance UID",
    "VMI80": "MonoE 80keV[HU] Series Instance UID",
    "VMI120": "MonoE 120keV[HU] Series Instance UID",
    "CaSupp25": "Calcium Suppression 25 Index[HU*] Series Instance UID",
    "CaSupp50": "Calcium Suppression 50 Index[HU*] Series Instance UID",
    "CaSupp75": "Calcium Suppression 75 Index[HU*] Series Instance UID",
    "CaSupp100": "Calcium Suppression 100 Index[HU*] Series Instance UID",
}

# iCloud sync can create broken copies such as "1-001 2.dcm", "1-001 3.dcm"
_ICLOUD_DUPLICATE = re.compile(r" \d+(\.[^.]*)?$")


def is_icloud_duplicate(name):
    """True for file names like '1-001 2.dcm' (duplicate created by iCloud)."""
    return bool(_ICLOUD_DUPLICATE.search(name))


def read_series_table(path):
    """Return {Patient ID: {reconstruction: Series Instance UID}} from the TCIA table."""
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            exam_id = row["Patient ID"].strip()
            out[exam_id] = {rec: (row.get(col) or "").strip() for rec, col in SERIES_COLUMNS.items()}
    return out


def index_folders(images_dir):
    """Walk the DICOM folder once and return all subfolders (faster than searching for every series)."""
    folders = []
    for root, dirs, _files in os.walk(images_dir):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        folders.append(root)
    return folders


def find_series_folder(folders, uid):
    """Return the folder whose name ends with the series UID (TCIA names it e.g. CT_<UID>), or None."""
    if not uid:
        return None
    for folder in folders:
        if os.path.basename(folder).endswith(uid):
            return folder
    return None


def read_volume(folder, log=print):
    """Read a series as a 3D SimpleITK image (values in HU), slices sorted by z position.

    Hidden files, iCloud duplicates ('xxx 2.dcm') and non-DICOM files are skipped.
    """
    import pydicom
    import SimpleITK as sitk

    slices = {}  # z position -> file path
    for name in sorted(os.listdir(folder)):
        if name.startswith(".") or is_icloud_duplicate(name):
            continue
        path = os.path.join(folder, name)
        if not os.path.isfile(path):
            continue
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=["ImagePositionPatient"])
            slices.setdefault(float(ds.ImagePositionPatient[2]), path)
        except Exception:
            log(f"    skipping (not a DICOM slice): {name}")
    if len(slices) < 2:
        raise ValueError(f"No DICOM slices in {folder}.")
    z = sorted(slices)

    # slice gaps should be constant; a larger gap means missing slices
    gaps = np.diff(z)
    if gaps.max() > 1.5 * np.median(gaps):
        log(f"    WARNING: missing slices (largest gap {gaps.max():.2f} mm, usual {np.median(gaps):.2f} mm)."
            " Download the series again, otherwise the masks will not align.")

    reader = sitk.ImageSeriesReader()
    reader.SetFileNames([slices[k] for k in z])
    return reader.Execute()  # Rescale Slope/Intercept is applied automatically -> HU
