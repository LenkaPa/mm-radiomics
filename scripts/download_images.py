"""Download the DICOM series needed by the pipeline from NCI Imaging Data Commons (IDC).

    python scripts/download_images.py --config config.local.yaml

Reads the Series Instance UIDs of the reconstructions listed in the configuration from the TCIA table
(paths.series_table) and downloads only those series into paths.images. The selected patients
(`patients` in the configuration) are respected. Running it again downloads only what is missing.
Folders are named CT_<Series Instance UID>, which is what the extraction step looks for.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mmrad import config, dicom  # noqa: E402


def selected_uids(cfg):
    """Return the Series Instance UIDs of the selected exams and reconstructions."""
    series = dicom.read_series_table(cfg["paths"]["series_table"])
    patients = cfg.get("patients", "all")
    uids = []
    for exam_id, recons in series.items():
        if patients not in (None, "all") and exam_id not in set(patients):
            continue
        uids += [recons[r] for r in cfg["reconstructions"] if recons.get(r)]
    return uids


def main(argv=None):
    parser = argparse.ArgumentParser(description="Download DICOM series from Imaging Data Commons")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--dry-run", action="store_true", help="only print the number of series and their size")
    args = parser.parse_args(argv)

    from idc_index import index

    cfg = config.load(args.config)
    uids = selected_uids(cfg)
    client = index.IDCClient()
    found = client.index[client.index["SeriesInstanceUID"].isin(uids)]
    size_gb = found["series_size_MB"].sum() / 1024
    print(f"Series requested: {len(uids)}, found in IDC: {len(found)}, total size: {size_gb:.1f} GB")
    missing = sorted(set(uids) - set(found["SeriesInstanceUID"]))
    for uid in missing:
        print(f"  not in IDC: {uid}")
    if args.dry_run or found.empty:
        return 0

    out = Path(cfg["paths"]["images"])
    out.mkdir(parents=True, exist_ok=True)
    client.download_from_selection(
        seriesInstanceUID=list(found["SeriesInstanceUID"]),
        downloadDir=str(out),
        dirTemplate="%PatientID/%Modality_%SeriesInstanceUID",
        use_s5cmd_sync=True,
    )
    print(f"Done: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
