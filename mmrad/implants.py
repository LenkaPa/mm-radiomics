"""Automatic detection of vertebrae with metal implants, which are left out of the healthy bone.

For every exam, one reconstruction (`implants.reconstruction`) is searched for metal: voxels at or above
`implants.threshold`. Calcium suppression 100 is used by default, because it darkens even dense bone while
metal stays bright. Metal parts joined by voxels at or above the lower `implants.join_threshold` form one
object (e.g. two screws and a rod; thin rods look darker because of the partial volume effect). A vertebra is
excluded when
  - at least `implants.min_voxels` metal voxels lie inside its mask, or
  - it lies between two such vertebrae joined by the same metal object.

Outputs: results/implants.csv (one row per exam) and results/implants/<exam>.png (projections with the
vertebra labels, only for exams with an implant, for a visual check). Exams already searched with the same
settings are not searched again.
"""
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from mmrad import dicom, inventory

DEFAULTS = {"detect": True, "reconstruction": "CaSupp100", "threshold": 1000, "join_threshold": 700, "min_voxels": 5}
SEARCH_KEYS = ("threshold", "join_threshold", "min_voxels")
COLUMNS = ["exam", "reconstruction", *SEARCH_KEYS, "status", "excluded_vertebrae",
           "metal_vertebrae", "n_metal_voxels", "max_value", "message"]


def settings(cfg):
    """Detection settings from config.yaml, completed with the defaults."""
    return {**DEFAULTS, **(cfg.get("implants") or {})}


def find_metal_vertebrae(image, spine, threshold, min_voxels, join_threshold=None):
    """Return ({vertebra label: number of metal voxels}, sorted labels to exclude).

    image, spine: arrays (z, y, x) of the same shape. Vertebrae are ordered by their z position,
    so the rule does not depend on the numbering of the labels."""
    import SimpleITK as sitk

    metal = image >= threshold
    inside = metal & (spine > 0)
    labels, counts = np.unique(spine[inside], return_counts=True)
    touched = {int(label): int(n) for label, n in zip(labels, counts) if n >= min_voxels}
    if not touched:
        return {}, []

    joining = metal if join_threshold is None else image >= min(threshold, join_threshold)
    objects = sitk.GetArrayFromImage(
        sitk.ConnectedComponent(sitk.GetImageFromArray(joining.astype(np.uint8)), True))
    center = {int(label): float(np.nonzero(spine == label)[0].mean()) for label in np.unique(spine) if label > 0}
    excluded = set(touched)
    for obj in np.unique(objects[inside]):
        joined = [center[int(label)] for label in np.unique(spine[inside & (objects == obj)])
                  if int(label) in touched]
        if joined:
            excluded |= {label for label, z in center.items() if min(joined) <= z <= max(joined)}
    return touched, sorted(excluded)


def crop_box(spine, spacing_zyx, margin_mm=40):
    """Slices of a box around the spine with a margin in mm."""
    return tuple(slice(max(0, int(i.min() - margin_mm / s)), int(i.max() + margin_mm / s) + 1)
                 for i, s in zip(np.nonzero(spine), spacing_zyx))


def save_picture(image, spine, spacing_zyx, excluded, path, title, vmax):
    """Save sagittal and coronal maximum intensity projections; labels of excluded vertebrae are red."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 14))
    FigureCanvasAgg(fig)
    for ax, axis, name in zip(fig.subplots(1, 2), (2, 1), ("sagittal", "coronal")):
        ax.imshow(image.max(axis=axis), cmap="gray", vmin=0, vmax=vmax, origin="lower",
                  aspect=spacing_zyx[0] / spacing_zyx[3 - axis])
        for label in np.unique(spine[spine > 0]):
            ax.text(5, np.nonzero(spine == label)[0].mean(), str(label), fontsize=11, va="center",
                    color="red" if label in excluded else "yellow")
        ax.set_title(name)
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=100)


def search_exam(exam, folder, spine_path, opts, picture_dir):
    """Search one exam; returns its row for implants.csv."""
    import SimpleITK as sitk

    from mmrad import extract

    row = {"exam": exam, **{k: opts[k] for k in ("reconstruction", *SEARCH_KEYS)}}
    if folder is None:
        return {**row, "status": "not searched", "message": f"{opts['reconstruction']} series not found"}
    messages = []
    try:
        volume = dicom.read_volume(folder, log=lambda m: messages.append(m.strip()))
        spine = extract.load_mask_on_image(spine_path, volume)
        if not spine.any():
            raise ValueError("spine mask is empty on this image")
        spacing = tuple(reversed(volume.GetSpacing()))
        box = crop_box(spine, spacing)
        image, spine = sitk.GetArrayFromImage(volume)[box], spine[box]
        touched, excluded = find_metal_vertebrae(image, spine, opts["threshold"], opts["min_voxels"],
                                                 opts["join_threshold"])
        if excluded:
            save_picture(image, spine, spacing, excluded, Path(picture_dir) / f"{exam}.png",
                         f"{exam} {opts['reconstruction']}", vmax=opts["threshold"])
    except Exception as e:  # one broken exam does not stop the whole run
        return {**row, "status": "not searched", "message": str(e)}
    return {**row, "status": "implant" if excluded else "no implant",
            "excluded_vertebrae": " ".join(map(str, excluded)), "metal_vertebrae": " ".join(map(str, touched)),
            "n_metal_voxels": sum(touched.values()), "max_value": float(image[spine > 0].max()),
            "message": "; ".join(messages)}


def _init_worker():
    import SimpleITK as sitk

    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)


def read_table(cfg):
    """Rows of results/implants.csv found with the current settings: {exam: row}."""
    path, opts = Path(cfg["paths"]["output"]) / "implants.csv", settings(cfg)
    if not opts["detect"] or not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {r["exam"]: r for r in csv.DictReader(f)
                if r["reconstruction"] == opts["reconstruction"]
                and all(k in r and float(r[k]) == opts[k] for k in SEARCH_KEYS)}


def excluded_vertebrae(cfg):
    """{exam: labels} left out of the healthy bone: detected implants and `exclude_vertebrae` from config.yaml."""
    out = {exam: set(labels) for exam, labels in (cfg.get("exclude_vertebrae") or {}).items()}
    for exam, row in read_table(cfg).items():
        if row["excluded_vertebrae"]:
            out.setdefault(exam, set()).update(int(v) for v in row["excluded_vertebrae"].split())
    return {exam: sorted(labels) for exam, labels in out.items()}


def run(cfg):
    """Pipeline step: search all selected exams for metal implants and save results/implants.csv."""
    opts, paths = settings(cfg), cfg["paths"]
    if not opts["detect"]:
        print("Implant detection is switched off (implants.detect: false).")
        return {}
    out = Path(paths["output"])
    picture_dir = out / "implants"
    picture_dir.mkdir(parents=True, exist_ok=True)

    exams = inventory.select_patients(inventory.find_mask_exams(paths["masks"]), cfg.get("patients", "all"))
    rows = {exam: r for exam, r in read_table(cfg).items() if r["status"] != "not searched"}
    todo = [exam for exam in exams if exam not in rows]
    if todo:
        series = dicom.read_series_table(paths["series_table"])
        folders = dicom.index_folders(paths["images"])
        jobs = [(exam, dicom.find_series_folder(folders, series.get(exam, {}).get(opts["reconstruction"], "")),
                 exams[exam][0], opts, picture_dir) for exam in todo]
        workers = max(1, int(cfg["extraction"].get("workers", 1) or 1))
        print(f"Searching {len(jobs)} exams for metal implants ({opts['reconstruction']}, workers: {workers})")
        if workers == 1:
            results = (search_exam(*job) for job in jobs)
        else:
            pool = ProcessPoolExecutor(max_workers=workers, initializer=_init_worker)
            results = (f.result() for f in as_completed([pool.submit(search_exam, *job) for job in jobs]))
        for row in results:
            rows[row["exam"]] = row
        if workers > 1:
            pool.shutdown()
        with open(out / "implants.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows[exam] for exam in sorted(rows))

    selected = [rows[exam] for exam in exams]
    for row in selected:
        if row["status"] == "implant":
            print(f"  {row['exam']}: excluded vertebrae {row['excluded_vertebrae']}")
        elif row["status"] == "not searched":
            print(f"  WARNING {row['exam']}: not searched for implants ({row['message']})")
    print(f"Exams with implants: {sum(r['status'] == 'implant' for r in selected)} of {len(selected)}"
          f" -> {out / 'implants.csv'}")
    return {r["exam"]: r for r in selected}
