"""Find vertebrae with metal implants, to fill in `exclude_vertebrae` in the configuration.

    python scripts/find_implants.py --config config.yaml --exams Myel_001 Myel_040

For every exam, counts the very bright voxels inside each vertebra of the spine mask and saves
  - results/implants/implants.csv: one row per vertebra (label, maximum value, number of bright voxels),
  - results/implants/<exam>.png: sagittal and coronal maximum intensity projections with the vertebra labels.
The final choice of vertebrae is made from the pictures, because a rod can pass behind a vertebra
without touching its mask.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mmrad import config, dicom, extract, inventory  # noqa: E402

COLUMNS = ["exam", "reconstruction", "vertebra", "n_voxels", "max", "n_bright"]


def bright_voxels(image, spine, threshold):
    """Return {vertebra label: (number of voxels, maximum value, number of voxels >= threshold)}."""
    out = {}
    for label in np.unique(spine):
        if label == 0:
            continue
        values = image[spine == label]
        out[int(label)] = (int(values.size), float(values.max()), int((values >= threshold).sum()))
    return out


def save_picture(image, spine, spacing_zyx, bright, path, title, vmax, margin_mm=40):
    """Save sagittal and coronal maximum intensity projections; labels with bright voxels are red."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nonzero = np.nonzero(spine)
    box = tuple(slice(max(0, int(i.min() - margin_mm / s)), int(i.max() + margin_mm / s) + 1)
                for i, s in zip(nonzero, spacing_zyx))
    image, spine = image[box], spine[box]
    fig, axes = plt.subplots(1, 2, figsize=(12, 14))
    for ax, axis, name in ((axes[0], 2, "sagittal"), (axes[1], 1, "coronal")):
        ax.imshow(image.max(axis=axis), cmap="gray", vmin=0, vmax=vmax, origin="lower",
                  aspect=spacing_zyx[0] / spacing_zyx[3 - axis])
        for label, (_n, _max, n_bright) in bright.items():
            z, y, x = np.nonzero(spine == label)
            ax.text(5, z.mean(), str(label), fontsize=11, va="center",
                    color="red" if n_bright else "yellow")
        ax.set_title(name)
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Find vertebrae with metal implants")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--exams", nargs="+", required=True, help="exam IDs, e.g. Myel_001 Myel_018_a")
    parser.add_argument("--reconstruction", default="CaSupp100",
                        help="calcium suppression 100 separates metal from dense bone")
    parser.add_argument("--threshold", type=float, default=1000,
                        help="voxels at or above this value are counted")
    args = parser.parse_args(argv)

    import SimpleITK as sitk

    cfg = config.load(args.config)
    paths = cfg["paths"]
    out_dir = Path(paths["output"]) / "implants"
    out_dir.mkdir(parents=True, exist_ok=True)
    masks = inventory.find_mask_exams(paths["masks"])
    series = dicom.read_series_table(paths["series_table"])
    folders = dicom.index_folders(paths["images"])

    rows = []
    for exam in args.exams:
        folder = dicom.find_series_folder(folders, series.get(exam, {}).get(args.reconstruction, ""))
        if exam not in masks or folder is None:
            print(f"{exam}: masks or image series not found, skipping")
            continue
        volume = dicom.read_volume(folder)
        spine = extract.load_mask_on_image(masks[exam][0], volume)
        image = sitk.GetArrayFromImage(volume)
        bright = bright_voxels(image, spine, args.threshold)
        print(f"{exam} {args.reconstruction}: vertebrae with voxels >= {args.threshold:g}")
        for label, (n, maximum, n_bright) in bright.items():
            rows.append([exam, args.reconstruction, label, n, maximum, n_bright])
            if n_bright:
                print(f"  label {label}: {n_bright} voxels, max {maximum:.0f}")
        save_picture(image, spine, tuple(reversed(volume.GetSpacing())), bright, out_dir / f"{exam}.png",
                     f"{exam} {args.reconstruction}", vmax=args.threshold)

    with open(out_dir / "implants.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        writer.writerows(rows)
    print(f"Saved to {out_dir}")


if __name__ == "__main__":
    main()
