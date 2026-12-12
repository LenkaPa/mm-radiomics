"""Hledání a načítání DICOM sérií (VMI 40 keV, potlačení vápníku)."""
import csv
import os
import re

import numpy as np

# název rekonstrukce v config.yaml -> sloupec v tabulce TCIA (Table_of_image_data_description.tsv)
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

# iCloud při synchronizaci vytváří rozbité kopie "1-001 2.dcm", "1-001 3.dcm" ...
_ICLOUD_DUPLICATE = re.compile(r" \d+(\.[^.]*)?$")


def is_icloud_duplicate(name):
    return bool(_ICLOUD_DUPLICATE.search(name))


def read_series_table(path):
    """Vrátí {Patient ID: {rekonstrukce: Series Instance UID}} z tabulky TCIA."""
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            exam_id = row["Patient ID"].strip()
            out[exam_id] = {rec: (row.get(col) or "").strip() for rec, col in SERIES_COLUMNS.items()}
    return out


def index_folders(images_dir):
    """Jednou projde složku s DICOM a vrátí seznam všech podsložek (rychlejší než hledat pokaždé)."""
    folders = []
    for root, dirs, _files in os.walk(images_dir):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        folders.append(root)
    return folders


def find_series_folder(folders, uid):
    """Najde složku, jejíž název končí UID série (TCIA ji pojmenuje např. CT_<UID>)."""
    if not uid:
        return None
    for folder in folders:
        if os.path.basename(folder).endswith(uid):
            return folder
    return None


def read_volume(folder, log=print):
    """Načte sérii jako 3D obraz SimpleITK (hodnoty v HU), řezy seřadí podle polohy z.

    Přeskočí skryté soubory, duplikáty z iCloudu ('xxx 2.dcm') a soubory, které nejsou DICOM.
    """
    import pydicom
    import SimpleITK as sitk

    slices = {}  # poloha z -> cesta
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
            log(f"    přeskakuji (není DICOM řez): {name}")
    if len(slices) < 2:
        raise ValueError(f"Ve složce {folder} nejsou DICOM řezy.")
    z = sorted(slices)

    # mezery mezi řezy mají být všude stejné, jinak některé řezy chybí
    gaps = np.diff(z)
    if gaps.max() > 1.5 * np.median(gaps):
        log(f"    POZOR: chybí řezy (největší mezera {gaps.max():.2f} mm, běžná {np.median(gaps):.2f} mm)."
            " Stáhni sérii znovu, jinak masky nebudou sedět.")

    reader = sitk.ImageSeriesReader()
    reader.SetFileNames([slices[k] for k in z])
    return reader.Execute()  # Rescale Slope/Intercept se použije samo -> HU
