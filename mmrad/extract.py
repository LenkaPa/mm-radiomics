"""Step 2: radiomic feature extraction (PyRadiomics) for every exam and reconstruction.

For every exam x reconstruction:
  1. find the DICOM series by its Series Instance UID from the TCIA table,
  2. read it as a 3D image (slices sorted by z, iCloud duplicates skipped),
  3. resample the spine and lesion masks onto the image grid (by physical position),
  4. crop a box around the spine (faster computation),
  5. build ROIs: each lesion, healthy bone of the whole spine (without vertebrae with metal implants,
     see implants.py), optionally each vertebra,
  6. compute features and save results/features/<exam>_<reconstruction>.csv,
  7. for the robustness analysis (RQ1), compute the same ROIs again with perturbed masks
     (eroded / dilated) and with a different resampling voxel size, and save them to
     results/perturbations/<exam>_<reconstruction>.csv with a column `perturbation`.

Existing files are not recomputed, so an interrupted run continues where it stopped; when the features
of an exam already exist, only its perturbations are computed. Exams can be processed in parallel
(`extraction.workers`). At the end all files are merged into results/features.csv and
results/perturbations.csv.
"""
import csv
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from mmrad import dicom, implants, inventory, roi
from mmrad.inventory import patient_of


def make_extractor(cfg, resample_mm=None):
    """Create the PyRadiomics extractor from params/pyradiomics.yaml; bin width and resampling come from config.yaml.
    resample_mm overrides the voxel size (used for the resampling perturbations)."""
    from radiomics import featureextractor, logger

    logger.setLevel(40)  # errors only
    ext = cfg["extraction"]
    extractor = featureextractor.RadiomicsFeatureExtractor(str(ext["params_file"]))
    extractor.settings["binWidth"] = ext["bin_width"]
    if resample_mm is None:
        resample_mm = ext["resample_mm"]
    elif np.isscalar(resample_mm):
        resample_mm = [float(resample_mm)] * 3
    extractor.settings["resampledPixelSpacing"] = [float(v) for v in resample_mm]
    return extractor


def perturbation_list(cfg, for_extraction=True):
    """Perturbations from config.yaml as a list of (name, kind, value):
    ('erode_1voxel', 'mask', 'erode_1voxel') or ('resample_0.8mm', 'resample', 0.8).
    For the extraction, the list is empty when robustness.extract_perturbations is false."""
    rob = cfg.get("robustness") or {}
    if for_extraction and not rob.get("extract_perturbations", True):
        return []
    pert = rob.get("perturbations") or {}
    out = []
    for name in pert.get("mask") or []:
        roi.parse_mask_perturbation(name)  # fails early on a wrong name
        out.append((name, "mask", name))
    for size in pert.get("resample_mm") or []:
        out.append((f"resample_{float(size):g}mm", "resample", float(size)))
    return out


def make_extractors(cfg):
    """Extractor for the original settings (key None) and one for each resampling perturbation."""
    extractors = {None: make_extractor(cfg)}
    for _name, kind, value in perturbation_list(cfg):
        if kind == "resample":
            extractors[value] = make_extractor(cfg, value)
    return extractors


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


def extract_exam(cfg, extractors, exam_id, recon, series_folder, spine_path, lesion_path,
                 original=True, perturbations=(), log=print):
    """Extract features of all ROIs of one exam and reconstruction.

    Returns (rows, perturbed_rows): rows of the original ROIs (empty when original=False) and rows of the
    perturbed ROIs, one per ROI and perturbation. A perturbation that fails for one ROI (e.g. a small lesion
    that disappears after erosion) is skipped and logged."""
    image = dicom.read_volume(series_folder, log=log)
    log(f"    image {image.GetSize()} voxels, voxel size {np.round(image.GetSpacing(), 3)} mm")
    spine = load_mask_on_image(spine_path, image)
    lesions = load_mask_on_image(lesion_path, image)
    image, spine, lesions = crop_to_spine(image, spine, lesions, cfg["extraction"].get("crop_margin_voxels", 10))
    spacing_zyx = tuple(reversed(image.GetSpacing()))

    rows, perturbed_rows = [], []
    for name, roi_id, mask in make_rois(cfg, exam_id, spine, lesions, spacing_zyx, log=log):
        t = time.time()
        if not mask.any():
            log(f"    {name} {roi_id}: empty ROI, skipping")
            continue
        ids = {"exam": exam_id, "patient": patient_of(exam_id), "reconstruction": recon,
               "roi": name, "roi_id": roi_id}
        if original:
            features = compute(extractors[None], image, mask)
            rows.append({**ids, **features})
        for p_name, kind, value in perturbations:
            try:
                if kind == "mask":
                    p_mask = roi.perturb_mask(mask, value)
                    if not p_mask.any():
                        raise ValueError("mask is empty after the perturbation")
                    p_features = compute(extractors[None], image, p_mask)
                else:
                    p_features = compute(extractors[value], image, mask)
            except Exception as e:  # PyRadiomics refuses very small or flat ROIs
                log(f"    {name} {roi_id} {p_name}: skipped ({str(e).splitlines()[0] if str(e) else type(e).__name__})")
                continue
            perturbed_rows.append({**ids, "perturbation": p_name, **p_features})
        n_done = (1 if original else 0) + len(perturbations)
        log(f"    {name} {roi_id}: {n_done} feature sets ({time.time() - t:.0f} s)")
    return rows, perturbed_rows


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


# --- batch processing -----------------------------------------------------------------------------

_WORKER = {}  # extractors of one worker process, created once per process


def _init_worker(cfg):
    import SimpleITK as sitk

    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)  # parallel workers instead of threads in each
    _WORKER["cfg"] = cfg
    _WORKER["extractors"] = make_extractors(cfg)


def process_job(job, cfg=None, extractors=None):
    """Compute and save one exam x reconstruction. Returns (exam, recon, status, message, log lines).
    status is 'done' or 'error'. In a worker process cfg and extractors come from _init_worker."""
    cfg = cfg or _WORKER["cfg"]
    extractors = extractors or _WORKER["extractors"]
    lines = []

    def log(msg):
        lines.append(msg)
        if job["echo"]:
            print(msg, flush=True)

    start = time.time()
    try:
        rows, perturbed = extract_exam(cfg, extractors, job["exam"], job["recon"], job["folder"],
                                       job["spine"], job["lesions"], original=job["original"],
                                       perturbations=job["perturbations"], log=log)
    except Exception as e:  # one broken exam does not stop the whole run
        lines.append(traceback.format_exc())
        if job["echo"]:
            print(lines[-1], flush=True)
        return job["exam"], job["recon"], "error", str(e), lines
    if rows:
        write_csv(rows, job["features_out"])
    if perturbed:
        write_csv(perturbed, job["perturbations_out"])
    return job["exam"], job["recon"], "done", f"{time.time() - start:.0f} s", lines


def run(cfg):
    """Pipeline step: extract features (and their perturbations) for all selected exams and reconstructions."""
    implants.run(cfg)
    cfg = {**cfg, "exclude_vertebrae": implants.excluded_vertebrae(cfg)}
    paths = cfg["paths"]
    out_dir = Path(paths["output"]) / "features"
    pert_dir = Path(paths["output"]) / "perturbations"
    out_dir.mkdir(parents=True, exist_ok=True)
    perturbations = perturbation_list(cfg)
    if perturbations:
        pert_dir.mkdir(parents=True, exist_ok=True)
        print(f"Perturbations for RQ1: {', '.join(p[0] for p in perturbations)}")
    workers = max(1, int(cfg["extraction"].get("workers", 1) or 1))

    exams = inventory.select_patients(inventory.find_mask_exams(paths["masks"]), cfg.get("patients", "all"))
    series = dicom.read_series_table(paths["series_table"])
    print(f"Scanning DICOM folder {paths['images']} ...")
    folders = dicom.index_folders(paths["images"])

    jobs, skipped, failed = [], 0, []
    for exam_id, (spine_path, lesion_path) in exams.items():
        for recon in cfg["reconstructions"]:
            features_out = out_dir / f"{exam_id}_{recon}.csv"
            perturbations_out = pert_dir / f"{exam_id}_{recon}.csv"
            original = not features_out.exists()
            todo = perturbations if perturbations and not perturbations_out.exists() else []
            if not original and not todo:
                skipped += 1
                continue
            uid = series.get(exam_id, {}).get(recon, "")
            folder = dicom.find_series_folder(folders, uid)
            if folder is None:
                print(f"  {exam_id} {recon}: series not found (UID {uid or 'missing in table'}), skipping")
                failed.append((exam_id, recon, "series not found"))
                continue
            jobs.append({"exam": exam_id, "recon": recon, "folder": folder, "spine": spine_path,
                         "lesions": lesion_path, "original": original, "perturbations": todo,
                         "features_out": features_out, "perturbations_out": perturbations_out,
                         "echo": workers == 1})
    print(f"To compute: {len(jobs)}, already done: {skipped}, workers: {workers}")

    done = 0

    def report(result, i):
        nonlocal done
        exam_id, recon, status, message, lines = result
        if status == "done":
            done += 1
            print(f"  [{i}/{len(jobs)}] {exam_id} {recon} done in {message}", flush=True)
        else:
            failed.append((exam_id, recon, message))
            print(f"  [{i}/{len(jobs)}] {exam_id} {recon} ERROR: {message}", flush=True)
            if workers > 1:
                print("\n".join(lines[-3:]), flush=True)

    if workers == 1:
        extractors = make_extractors(cfg)
        for i, job in enumerate(jobs, 1):
            print(f"  {job['exam']} {job['recon']}" + ("" if job["original"] else " (perturbations only)"),
                  flush=True)
            report(process_job(job, cfg, extractors), i)
    elif jobs:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(cfg,)) as pool:
            futures = {pool.submit(process_job, job): job for job in jobs}
            for i, future in enumerate(as_completed(futures), 1):
                job = futures[future]
                try:
                    result = future.result()
                except Exception as e:  # e.g. a worker killed for lack of memory
                    result = (job["exam"], job["recon"], "error", f"worker failed: {e!r}", [])
                report(result, i)

    table = combine(out_dir, Path(paths["output"]) / "features.csv")
    if perturbations:
        p_table = combine(pert_dir, Path(paths["output"]) / "perturbations.csv")
    print(f"Computed {done}, already done {skipped}, errors {len(failed)}.")
    for exam_id, recon, why in failed:
        print(f"  ERROR {exam_id} {recon}: {why}")
    if table is not None:
        print(f"All features: {Path(paths['output']) / 'features.csv'} ({len(table)} rows)")
    if perturbations and p_table is not None:
        print(f"Perturbed features: {Path(paths['output']) / 'perturbations.csv'} ({len(p_table)} rows)")
    return failed
