"""Step 1: find exams and pair spine and lesion masks."""
from pathlib import Path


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


def run(cfg, check_only=False):
    """Print how many exams were found and warn about missing input files."""
    paths = cfg["paths"]
    exams = select_patients(find_mask_exams(paths["masks"]), cfg.get("patients", "all"))
    print(f"Exams with masks found: {len(exams)}")
    for name in ("images", "series_table", "clinical"):
        if name in paths and not Path(paths[name]).exists():
            print(f"WARNING: {name} ({paths[name]}) does not exist")
    # TODO: match DICOM series to masks by UID, check geometry, link clinical data, save results/inventory.csv
    return exams
