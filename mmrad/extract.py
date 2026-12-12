"""Krok 2: extrakce radiomických příznaků (PyRadiomics) pro každé vyšetření a rekonstrukci.

Pro každé vyšetření × rekonstrukci:
  1. najde DICOM sérii podle Series Instance UID z tabulky TCIA,
  2. načte ji jako 3D obraz (řezy podle polohy z, bez duplikátů z iCloudu),
  3. přenese masky páteře a lézí na mřížku obrazu (podle polohy v mm),
  4. vyřízne kvádr kolem páteře (rychlejší výpočet),
  5. připraví ROI: každá léze zvlášť, zdravá kost celé páteře, volitelně každý obratel,
  6. spočítá příznaky a uloží results/features/<vyšetření>_<rekonstrukce>.csv.

Hotové soubory se znovu nepočítají, takže přerušený běh pokračuje tam, kde skončil.
Na konci se všechny soubory spojí do results/features.csv.
(Perturbace pro robustnost přijdou později v kroku robustness.)
"""
import csv
import os
import re
import time
import traceback
from pathlib import Path

import numpy as np

from mmrad import dicom, inventory, roi


def patient_of(exam_id):
    """Myel_012_a -> Myel_012 (opakovaná vyšetření jednoho pacienta)."""
    return re.sub(r"_[a-z]$", "", exam_id)


# ---------- PyRadiomics ----------
def make_extractor(cfg):
    """Nastavení z params/pyradiomics.yaml, šířka binu a převzorkování z config.yaml."""
    from radiomics import featureextractor, logger

    logger.setLevel(40)  # jen chyby
    ext = cfg["extraction"]
    extractor = featureextractor.RadiomicsFeatureExtractor(str(ext["params_file"]))
    extractor.settings["binWidth"] = ext["bin_width"]
    extractor.settings["resampledPixelSpacing"] = list(ext["resample_mm"])
    return extractor


def compute(extractor, image, mask_array):
    import SimpleITK as sitk

    mask = sitk.GetImageFromArray(mask_array.astype(np.uint8))
    mask.CopyInformation(image)
    result = extractor.execute(image, mask)
    return {k.replace("original_", ""): float(np.real(v)) for k, v in result.items()
            if not k.startswith("diagnostics_")}


# ---------- obraz a masky ----------
def load_mask_on_image(path, image):
    """Načte NIfTI masku a převzorkuje ji na mřížku obrazu (nejbližší soused).
    Nutné, protože VMI a Ca-suprese mají jiný počet řezů než masky."""
    import SimpleITK as sitk

    mask = sitk.ReadImage(str(path))
    mask = sitk.Resample(mask, image, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt16)
    return sitk.GetArrayFromImage(mask)  # (z, y, x)


def crop_to_spine(image, spine, lesions, margin=10):
    """Vyřízne kvádr kolem páteře (+ okraj) jednou pro všechny ROI.
    PyRadiomics převzorkovává na mřížku zarovnanou k začátku obrazu, proto stejný výřez pro všechny ROI."""
    z, y, x = np.nonzero((spine > 0) | (lesions > 0))
    if len(z) == 0:
        raise ValueError("Maska páteře je na tomto obraze prázdná (nesedí geometrie?).")
    lo = [max(0, int(c.min()) - margin) for c in (x, y, z)]
    hi = [min(n, int(c.max()) + margin + 1) for c, n in zip((x, y, z), image.GetSize())]
    return (image[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]],
            spine[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]],
            lesions[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]])


def make_rois(cfg, exam_id, spine, lesions, spacing_zyx, log=print):
    """Seznam (roi, roi_id, binární maska)."""
    ext, roi_cfg = cfg["extraction"], cfg["roi"]
    if roi_cfg.get("healthy_bone", "vertebra_minus_lesions") != "vertebra_minus_lesions":
        raise NotImplementedError("healthy_bone: trabecular zatím není hotové, použij vertebra_minus_lesions.")
    voxel_mm3 = float(np.prod(spacing_zyx))
    margin_mm = roi_cfg["lesion_dilation_mm"]
    exclude = (cfg.get("exclude_vertebrae") or {}).get(exam_id, [])
    max_lesions = ext.get("max_lesions")
    rois = []

    lesion_ids = [int(i) for i in np.unique(lesions) if i != 0]
    n_lesions = 0
    for lesion_id in lesion_ids:
        mask = lesions == lesion_id
        if mask.sum() * voxel_mm3 < roi_cfg["lesion_min_volume_mm3"]:
            continue
        rois.append(("lesion", lesion_id, mask))
        n_lesions += 1
        if max_lesions is not None and n_lesions >= max_lesions:
            break
    log(f"    lézí v masce {len(lesion_ids)}, počítám {n_lesions}")

    if ext.get("healthy_bone", True):
        rois.append(("healthy_bone", 0, roi.healthy_bone(spine, lesions, spacing_zyx, margin_mm, exclude)))
    if ext.get("per_vertebra", False):
        for label, mask in roi.healthy_bone_per_vertebra(spine, lesions, spacing_zyx, margin_mm, exclude).items():
            rois.append(("vertebra", label, mask))
    return rois


# ---------- jedno vyšetření ----------
def extract_exam(cfg, extractor, exam_id, recon, series_folder, spine_path, lesion_path, log=print):
    image = dicom.read_volume(series_folder, log=log)
    log(f"    obraz {image.GetSize()} voxelů, voxel {np.round(image.GetSpacing(), 3)} mm")
    spine = load_mask_on_image(spine_path, image)
    lesions = load_mask_on_image(lesion_path, image)
    image, spine, lesions = crop_to_spine(image, spine, lesions, cfg["extraction"].get("crop_margin_voxels", 10))
    spacing_zyx = tuple(reversed(image.GetSpacing()))

    rows = []
    for name, roi_id, mask in make_rois(cfg, exam_id, spine, lesions, spacing_zyx, log=log):
        t = time.time()
        if not mask.any():
            log(f"    {name} {roi_id}: prázdná ROI, přeskakuji")
            continue
        features = compute(extractor, image, mask)
        rows.append({"exam": exam_id, "patient": patient_of(exam_id), "reconstruction": recon,
                     "roi": name, "roi_id": roi_id, **features})
        log(f"    {name} {roi_id}: {len(features)} příznaků ({time.time() - t:.0f} s)")
    return rows


def write_csv(rows, path):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)  # soubor vznikne až celý -> přerušený běh nenechá polovičatý výsledek


def combine(features_dir, out_path):
    import pandas as pd

    files = sorted(Path(features_dir).glob("*.csv"))
    if not files:
        return None
    table = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    table.to_csv(out_path, index=False)
    return table


# ---------- krok pipeline ----------
def run(cfg):
    paths = cfg["paths"]
    out_dir = Path(paths["output"]) / "features"
    out_dir.mkdir(parents=True, exist_ok=True)

    exams = inventory.select_patients(inventory.find_mask_exams(paths["masks"]), cfg.get("patients", "all"))
    series = dicom.read_series_table(paths["series_table"])
    print(f"Prohledávám DICOM složku {paths['images']} ...")
    folders = dicom.index_folders(paths["images"])
    extractor = make_extractor(cfg)

    done, skipped, failed = 0, 0, []
    for exam_id, (spine_path, lesion_path) in exams.items():
        for recon in cfg["reconstructions"]:
            out_path = out_dir / f"{exam_id}_{recon}.csv"
            if out_path.exists():
                skipped += 1
                continue
            uid = series.get(exam_id, {}).get(recon, "")
            folder = dicom.find_series_folder(folders, uid)
            if folder is None:
                print(f"  {exam_id} {recon}: série nenalezena (UID {uid or 'chybí v tabulce'}), přeskakuji")
                failed.append((exam_id, recon, "série nenalezena"))
                continue
            print(f"  {exam_id} {recon}")
            start = time.time()
            try:
                rows = extract_exam(cfg, extractor, exam_id, recon, folder, spine_path, lesion_path)
            except Exception as e:  # jedno vadné vyšetření nezastaví celý běh
                traceback.print_exc()
                failed.append((exam_id, recon, str(e)))
                continue
            if rows:
                write_csv(rows, out_path)
                done += 1
                print(f"    hotovo za {time.time() - start:.0f} s -> {out_path}")

    table = combine(out_dir, Path(paths["output"]) / "features.csv")
    print(f"Spočítáno {done}, už hotových {skipped}, chyb {len(failed)}.")
    for exam_id, recon, why in failed:
        print(f"  CHYBA {exam_id} {recon}: {why}")
    if table is not None:
        print(f"Všechny příznaky: {Path(paths['output']) / 'features.csv'} ({len(table)} řádků)")
    return failed
