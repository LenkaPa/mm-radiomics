"""Step 1: find exams, pair spine and lesion masks, check the inputs and save results/inventory.csv.

For every exam x reconstruction the inventory records whether the DICOM series exists, its geometry
(number of slices, slice spacing, missing slices), whether the image and the masks have the same axes
and overlap in space, the number of lesions, the link to the clinical tables and which outputs already
exist. Only DICOM headers are read, so the check is fast and computes no features.
"""
import csv
import os
import re
from pathlib import Path

import numpy as np

from mmrad import dicom

COLUMNS = ["exam", "patient", "reconstruction", "status", "series_uid", "series_found", "n_slices",
           "slice_spacing_mm", "pixel_spacing_mm", "missing_slices", "axes_match", "mask_inside_image_pct",
           "n_lesions", "n_lesions_extracted", "excluded_vertebrae", "in_clinical_table", "in_fnb_table",
           "features_done", "perturbations_done", "warnings"]


def patient_of(exam_id):
    """Patient ID from exam ID: Myel_012_a -> Myel_012 (repeated exams of one patient)."""
    return re.sub(r"_[a-z]$", "", exam_id)


def find_mask_exams(masks_dir):
    """Return {exam ID: (spine mask, lesion mask)} for exams that have both masks."""
    exams = {}
    for spine in sorted(Path(masks_dir).rglob("*_spine_segmentation.nii.gz")):
        exam_id = spine.name.replace("_spine_segmentation.nii.gz", "")
        lesions = spine.with_name(f"{exam_id}_lesions_segmentation.nii.gz")
        if lesions.exists():
            exams[exam_id] = (spine, lesions)
    return exams


def select_patients(exams, patients):
    """Keep only the exams listed in config (`patients: all` keeps everything)."""
    if patients in (None, "all"):
        return exams
    return {k: v for k, v in exams.items() if k in set(patients)}


# --- geometry -------------------------------------------------------------------------------------

def series_geometry(folder):
    """Geometry of a DICOM series from its headers only (no pixel data).

    Returns a dict with n_slices, slice_spacing (median gap of z positions), max_gap, pixel_spacing
    (row, column), axes (3x3, columns = directions of the x, y, z index axes) and bbox (min and max
    physical corner, LPS mm)."""
    import pydicom

    positions, first = {}, None
    for name in sorted(os.listdir(folder)):
        if name.startswith(".") or dicom.is_icloud_duplicate(name):
            continue
        path = os.path.join(folder, name)
        if not os.path.isfile(path):
            continue
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=[
                "ImagePositionPatient", "ImageOrientationPatient", "PixelSpacing", "Rows", "Columns"])
            position = [float(v) for v in ds.ImagePositionPatient]
        except Exception:
            continue
        positions.setdefault(position[2], position)
        if first is None:
            first = ds
    if first is None or len(positions) < 2:
        raise ValueError("no readable DICOM slices")

    z = sorted(positions)
    gaps = np.diff(z)
    row_dir = np.array([float(v) for v in first.ImageOrientationPatient[:3]])
    col_dir = np.array([float(v) for v in first.ImageOrientationPatient[3:]])
    pixel_spacing = [float(v) for v in first.PixelSpacing]  # (between rows, between columns)
    normal = np.array(positions[z[-1]]) - np.array(positions[z[0]])
    normal /= np.linalg.norm(normal)
    in_plane = [row_dir * pixel_spacing[1] * (int(first.Columns) - 1),
                col_dir * pixel_spacing[0] * (int(first.Rows) - 1)]
    corners = [np.array(positions[zz]) + a * in_plane[0] + b * in_plane[1]
               for zz in (z[0], z[-1]) for a in (0, 1) for b in (0, 1)]
    return {"n_slices": len(z), "slice_spacing": float(np.median(gaps)), "max_gap": float(gaps.max()),
            "pixel_spacing": pixel_spacing, "axes": np.column_stack([row_dir, col_dir, normal]),
            "bbox": (np.min(corners, axis=0), np.max(corners, axis=0))}


def mask_geometry(path):
    """Axes, physical bounding box of the non-zero voxels and voxel volume of a NIfTI mask."""
    import SimpleITK as sitk

    mask = sitk.ReadImage(str(path))
    array = sitk.GetArrayFromImage(mask)  # (z, y, x)
    axes = np.array(mask.GetDirection()).reshape(3, 3)
    nz = np.nonzero(array)
    if len(nz[0]) == 0:
        return {"axes": axes, "bbox": None, "array": array, "voxel_mm3": float(np.prod(mask.GetSpacing()))}
    lo = [int(c.min()) for c in reversed(nz)]  # (x, y, z) index
    hi = [int(c.max()) for c in reversed(nz)]
    corners = [mask.TransformContinuousIndexToPhysicalPoint((x, y, z))
               for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    return {"axes": axes, "bbox": (np.min(corners, axis=0), np.max(corners, axis=0)), "array": array,
            "voxel_mm3": float(np.prod(mask.GetSpacing()))}


def axes_match(image_axes, mask_axes, tol=0.99):
    """True when every mask axis is parallel to one of the image axes (same or opposite direction)."""
    dots = np.abs(np.asarray(mask_axes).T @ np.asarray(image_axes))
    return bool((dots.max(axis=1) > tol).all())


def inside_pct(mask_bbox, image_bbox, tol_mm=1.0):
    """Percentage of the mask bounding box volume that lies inside the image bounding box."""
    m_lo, m_hi = mask_bbox
    i_lo, i_hi = np.asarray(image_bbox[0]) - tol_mm, np.asarray(image_bbox[1]) + tol_mm
    size = np.maximum(m_hi - m_lo, 1e-6)
    overlap = np.clip(np.minimum(m_hi, i_hi) - np.maximum(m_lo, i_lo), 0, None)
    overlap = np.minimum(overlap, size)
    return float(100 * np.prod(overlap / size))


# --- clinical tables ------------------------------------------------------------------------------

def clinical_ids(paths, log=print):
    """Exam IDs listed in the TCIA clinical table and in the additional (FNB) table; None if not available."""
    tcia, fnb = None, None
    if paths.get("clinical") and Path(paths["clinical"]).exists():
        with open(paths["clinical"], newline="", encoding="utf-8", errors="replace") as f:
            tcia = {row["Patient ID"].strip() for row in csv.DictReader(f, delimiter="\t")}
    if paths.get("fnb_table") and Path(paths["fnb_table"]).exists():
        try:
            import pandas as pd

            table = pd.read_excel(paths["fnb_table"])
            id_column = next(c for c in table.columns if str(c).startswith("Patient ID"))
            fnb = {str(v).strip() for v in table[id_column].dropna()}
        except Exception as e:  # e.g. openpyxl not installed
            log(f"WARNING: cannot read {paths['fnb_table']}: {e}")
    return tcia, fnb


# --- step -----------------------------------------------------------------------------------------

def check_exam(cfg, exam_id, spine_path, lesion_path, series, folders, tcia_ids, fnb_ids, excluded_vertebrae):
    """Rows of the inventory for one exam (one row per reconstruction)."""
    out_dir = Path(cfg["paths"]["output"])
    min_volume = cfg["roi"]["lesion_min_volume_mm3"]
    excluded = excluded_vertebrae.get(exam_id, [])
    exam_warnings = []

    spine = mask_geometry(spine_path)
    lesions = mask_geometry(lesion_path)
    labels, counts = np.unique(lesions["array"], return_counts=True)
    volumes = counts[labels != 0] * lesions["voxel_mm3"]
    if spine["bbox"] is None:
        exam_warnings.append("spine mask is empty")
    if excluded:
        exam_warnings.append(f"vertebrae excluded: {excluded}")

    rows = []
    for recon in cfg["reconstructions"]:
        warnings = list(exam_warnings)
        uid = series.get(exam_id, {}).get(recon, "")
        folder = dicom.find_series_folder(folders, uid)
        row = {"exam": exam_id, "patient": patient_of(exam_id), "reconstruction": recon,
               "series_uid": uid, "series_found": folder is not None,
               "n_lesions": len(volumes), "n_lesions_extracted": int((volumes >= min_volume).sum()),
               "excluded_vertebrae": " ".join(map(str, excluded)),
               "in_clinical_table": None if tcia_ids is None else exam_id in tcia_ids,
               "in_fnb_table": None if fnb_ids is None else exam_id in fnb_ids,
               "features_done": (out_dir / "features" / f"{exam_id}_{recon}.csv").exists(),
               "perturbations_done": (out_dir / "perturbations" / f"{exam_id}_{recon}.csv").exists()}
        error = False
        if not uid:
            warnings.append("series UID missing in the table")
            error = True
        elif folder is None:
            warnings.append("series not found in the image folder")
            error = True
        else:
            try:
                geo = series_geometry(folder)
            except Exception as e:
                warnings.append(f"cannot read series: {e}")
                error = True
                geo = None
            if geo is not None:
                row.update(n_slices=geo["n_slices"], slice_spacing_mm=round(geo["slice_spacing"], 3),
                           pixel_spacing_mm=" x ".join(f"{v:.3f}" for v in geo["pixel_spacing"]),
                           missing_slices=geo["max_gap"] > 1.5 * geo["slice_spacing"],
                           axes_match=axes_match(geo["axes"], spine["axes"]))
                if row["missing_slices"]:
                    warnings.append(f"missing slices (largest gap {geo['max_gap']:.2f} mm)")
                if not row["axes_match"]:
                    warnings.append("mask axes differ from image axes")
                if spine["bbox"] is not None:
                    pct = inside_pct(spine["bbox"], geo["bbox"])
                    row["mask_inside_image_pct"] = round(pct, 1)
                    if pct == 0:
                        warnings.append("spine mask does not overlap the image")
                        error = True
                    elif pct < 99:
                        warnings.append(f"only {pct:.0f} % of the spine mask lies inside the image")
        if row["in_clinical_table"] is False:
            warnings.append("not in the clinical table")
        if row["in_fnb_table"] is False:
            warnings.append("not in the additional clinical table")
        row["status"] = "error" if error else ("warning" if warnings else "ok")
        row["warnings"] = "; ".join(warnings)
        rows.append(row)
    return rows


def run(cfg, check_only=False):
    """Check all selected exams and reconstructions and save results/inventory.csv.
    The same check runs in the --check mode and as the first step of a full run."""
    from mmrad import implants

    paths = cfg["paths"]
    exams = select_patients(find_mask_exams(paths["masks"]), cfg.get("patients", "all"))
    print(f"Exams with masks found: {len(exams)}")
    missing_inputs = [name for name in ("images", "series_table", "clinical", "fnb_table")
                      if name in paths and not Path(paths[name]).exists()]
    for name in missing_inputs:
        print(f"WARNING: {name} ({paths[name]}) does not exist")
    if "images" in missing_inputs or "series_table" in missing_inputs:
        print("Images or the series table are missing, inventory.csv is not created.")
        return exams

    series = dicom.read_series_table(paths["series_table"])
    print(f"Scanning DICOM folder {paths['images']} ...")
    folders = dicom.index_folders(paths["images"])
    tcia_ids, fnb_ids = clinical_ids(paths)
    excluded_vertebrae = implants.excluded_vertebrae(cfg)

    rows = []
    for i, (exam_id, (spine_path, lesion_path)) in enumerate(exams.items(), 1):
        try:
            exam_rows = check_exam(cfg, exam_id, spine_path, lesion_path, series, folders, tcia_ids, fnb_ids,
                                   excluded_vertebrae)
        except Exception as e:  # e.g. a broken mask file
            exam_rows = [{"exam": exam_id, "patient": patient_of(exam_id), "reconstruction": recon,
                          "status": "error", "warnings": f"cannot check exam: {e}"}
                         for recon in cfg["reconstructions"]]
        rows.extend(exam_rows)
        for row in exam_rows:
            if row["status"] != "ok":
                print(f"  {row['status'].upper()} {exam_id} {row['reconstruction']}: {row['warnings']}")
        if i % 10 == 0:
            print(f"  checked {i}/{len(exams)} exams", flush=True)

    out = Path(paths["output"])
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "inventory.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    n_status = {s: sum(r["status"] == s for r in rows) for s in ("ok", "warning", "error")}
    print(f"Images checked: {len(rows)} (ok {n_status['ok']}, warning {n_status['warning']},"
          f" error {n_status['error']}) -> {out / 'inventory.csv'}")
    print(f"Features done: {sum(bool(r.get('features_done')) for r in rows)},"
          f" perturbations done: {sum(bool(r.get('perturbations_done')) for r in rows)}")
    return exams
