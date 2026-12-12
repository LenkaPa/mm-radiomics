"""Step 2: radiomic feature extraction (PyRadiomics) for every exam and reconstruction.

For every exam x reconstruction:
  1. find the DICOM series by its Series Instance UID from the TCIA table,
  2. read it as a 3D image (slices sorted by z, iCloud duplicates skipped),
  3. resample the spine and lesion masks onto the image grid (by physical position),
  4. crop a box around the spine (faster computation),
  5. build ROIs: each lesion, healthy bone of the whole spine, optionally each vertebra,
  6. compute features and save results/features/<exam>_<reconstruction>.csv.

Existing files are not recomputed, so an interrupted run continues where it stopped.
At the end all files are merged into results/features.csv.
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
    """Patient ID from exam ID: Myel_012_a -> Myel_012 (repeated exams of one patient)."""
    return re.sub(r"_[a-z]$", "", exam_id)


def make_extractor(cfg):
    """Create the PyRadiomics extractor from params/pyradiomics.yaml; bin width and resampling come from config.yaml."""
    from radiomics import featureextractor, logger

    logger.setLevel(40)  # errors only
    ext = cfg["extraction"]
    extractor = featureextractor.RadiomicsFeatureExtractor(str(ext["params_file"]))
    extractor.settings["binWidth"] = ext["bin_width"]
    extractor.settings["resampledPixelSpacing"] = list(ext["resample_mm"])
    return extractor


def compute(extractor, image, mask_array):
    """Compute features for one binary mask; returns {feature name: value} without diagnostics."""
    import SimpleITK as sitk

    mask = sitk.GetImageFromArray(mask_array.astype(np.uint8))
    mask.CopyInformation(image)
    result = extractor.execute(image, mask)
    return {k.replace("original_", ""): float(np.real(v)) for k, v in result.items()
            if not k.startswith("diagnostics_")}


def load_mask_on_image(path, image):
    """Read a NIfTI mask and resample it onto the image grid (nearest neighbour).
    Needed because the reconstructions differ in the number of slices."""
    import SimpleITK as sitk

    mask = sitk.ReadImage(str(path))
    mask = sitk.Resample(mask, image, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt16)
    return sitk.GetArrayFromImage(mask)  # (z, y, x)


def crop_to_spine(image, spine, lesions, margin=10):
    """Crop the image and masks to a box around the spine (+ margin in voxels).
    The same crop is used for all ROIs, because PyRadiomics resamples on a grid aligned to the image origin."""
    z, y, x = np.nonzero((spine > 0) | (lesions > 0))
    if len(z) == 0:
        raise ValueError("Spine mask is empty on this image (geometry mismatch?).")
    lo = [max(0, int(c.min()) - margin) for c in (x, y, z)]
    hi = [min(n, int(c.max()) + margin + 1) for c, n in zip((x, y, z), image.GetSize())]
    return (image[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]],
            spine[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]],
            lesions[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]])


def make_rois(cfg, exam_id, spine, lesions, spacing_zyx, log=print):
    """Return a list of (roi name, roi id, binary mask) for one exam."""
    ext, roi_cfg = cfg["extraction"], cfg["roi"]
    if roi_cfg.get("healthy_bone", "vertebra_minus_lesions") != "vertebra_minus_lesions":
        raise NotImplementedError("healthy_bone: trabecular is not implemented yet, use vertebra_minus_lesions.")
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
    log(f"    lesions in mask: {len(lesion_ids)}, extracting: {n_lesions}")

    if ext.get("healthy_bone", True):
        rois.append(("healthy_bone", 0, roi.healthy_bone(spine, lesions, spacing_zyx, margin_mm, exclude)))
    if ext.get("per_vertebra", False):
        for label, mask in roi.healthy_bone_per_vertebra(spine, lesions, spacing_zyx, margin_mm, exclude).items():
            rois.append(("vertebra", label, mask))
    return rois


def extract_exam(cfg, extractor, exam_id, recon, series_folder, spine_path, lesion_path, log=print):
    """Extract features of all ROIs of one exam and reconstruction; returns a list of rows."""
    image = dicom.read_volume(series_folder, log=log)
    log(f"    image {image.GetSize()} voxels, voxel size {np.round(image.GetSpacing(), 3)} mm")
    spine = load_mask_on_image(spine_path, image)
    lesions = load_mask_on_image(lesion_path, image)
    image, spine, lesions = crop_to_spine(image, spine, lesions, cfg["extraction"].get("crop_margin_voxels", 10))
    spacing_zyx = tuple(reversed(image.GetSpacing()))

    rows = []
    for name, roi_id, mask in make_rois(cfg, exam_id, spine, lesions, spacing_zyx, log=log):
        t = time.time()
        if not mask.any():
            log(f"    {name} {roi_id}: empty ROI, skipping")
            continue
        features = compute(extractor, image, mask)
        rows.append({"exam": exam_id, "patient": patient_of(exam_id), "reconstruction": recon,
                     "roi": name, "roi_id": roi_id, **features})
        log(f"    {name} {roi_id}: {len(features)} features ({time.time() - t:.0f} s)")
    return rows


def write_csv(rows, path):
    """Write rows to CSV via a temporary file, so an interrupted run never leaves a partial file."""
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def combine(features_dir, out_path):
    """Merge all per-exam CSV files into one table."""
    import pandas as pd

    files = sorted(Path(features_dir).glob("*.csv"))
    if not files:
        return None
    table = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    table.to_csv(out_path, index=False)
    return table


def run(cfg):
    """Pipeline step: extract features for all selected exams and reconstructions."""
    paths = cfg["paths"]
    out_dir = Path(paths["output"]) / "features"
    out_dir.mkdir(parents=True, exist_ok=True)

    exams = inventory.select_patients(inventory.find_mask_exams(paths["masks"]), cfg.get("patients", "all"))
    series = dicom.read_series_table(paths["series_table"])
    print(f"Scanning DICOM folder {paths['images']} ...")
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
                print(f"  {exam_id} {recon}: series not found (UID {uid or 'missing in table'}), skipping")
                failed.append((exam_id, recon, "series not found"))
                continue
            print(f"  {exam_id} {recon}")
            start = time.time()
            try:
                rows = extract_exam(cfg, extractor, exam_id, recon, folder, spine_path, lesion_path)
            except Exception as e:  # one broken exam does not stop the whole run
                traceback.print_exc()
                failed.append((exam_id, recon, str(e)))
                continue
            if rows:
                write_csv(rows, out_path)
                done += 1
                print(f"    done in {time.time() - start:.0f} s -> {out_path}")

    table = combine(out_dir, Path(paths["output"]) / "features.csv")
    print(f"Extracted {done}, already done {skipped}, errors {len(failed)}.")
    for exam_id, recon, why in failed:
        print(f"  ERROR {exam_id} {recon}: {why}")
    if table is not None:
        print(f"All features: {Path(paths['output']) / 'features.csv'} ({len(table)} rows)")
    return failed
