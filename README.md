# mm-radiomics

Radiomic feature extraction pipeline for the Spinal-Multiple-Myeloma-SEG dataset (master's thesis, Brno University of Technology).

The pipeline extracts radiomic features from lesions and healthy vertebral bone in dual-energy CT
(virtual monoenergetic images at 40 keV and calcium-suppressed images), evaluates their robustness
and relates them to clinical markers of multiple myeloma. Results are summarised in an interactive HTML report.

> Work in progress.

## Data

Data are not part of this repository.

- Images and masks: Spinal-Multiple-Myeloma-SEG on TCIA, DOI [10.7937/k4qv-hh78](https://doi.org/10.7937/k4qv-hh78)
- Trabecular masks: Zenodo, DOI [10.5281/zenodo.21628232](https://doi.org/10.5281/zenodo.21628232)

The DICOM series used by the pipeline (VMI 40 keV and calcium suppression, ~182 GB) can be downloaded
directly from NCI Imaging Data Commons, where the collection is mirrored:

```bash
python scripts/download_images.py --config config.yaml --dry-run   # number of series and size
python scripts/download_images.py --config config.yaml             # download into paths.images
```

Only the reconstructions and patients listed in the configuration are downloaded; running it again
downloads only what is missing. The NIfTI masks and the TSV tables come from the TCIA collection page.

Expected layout:

```
data/
├── dicom/   # DICOM series (searched recursively)
├── masks/   # MM_NIfTI_Segmentation/Myel_XXX/*.nii.gz
├── Spinal-Multiple-Myeloma-SEG_Table_of_image_data_description.tsv   # Series Instance UIDs
└── Spinal-Multiple-Myeloma-SEG_Table_clinical_data.tsv
```

## Installation

The code is plain Python and runs the same on macOS, Linux and Windows. Only the one-time setup differs.

### 1. Install Miniforge (conda)

Follow <https://github.com/conda-forge/miniforge>.

### 2. Install a C compiler (needed once to build PyRadiomics)

| System | What to do |
|---|---|
| macOS | in Terminal: `xcode-select --install` |
| Linux | usually already present; otherwise e.g. `sudo apt install build-essential` |
| Windows | install [Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) with the *Desktop development with C++* workload |

### 3. Create the environment

Open a terminal (on Windows: *Miniforge Prompt* from the Start menu), go to the repository folder and run:

```bash
conda env create -f environment.yml
conda activate mmrad
```

After that, every command below is the same on all systems.

## Usage

```bash
python run.py --config config.yaml            # full run
python run.py --config config.yaml --check    # check inputs only
python run.py --config config.yaml --step report
```

All settings are in `config.yaml`. Outputs are written to `results/`.

To keep your own data paths out of git, copy the file to `config.local.yaml` (ignored by git),
edit the paths there and run with `--config config.local.yaml`.

### Feature extraction

```bash
python run.py --config config.yaml --step extract
```

For every exam × reconstruction the series is located by its Series Instance UID, the masks are resampled
onto the image grid, and PyRadiomics features are computed for each lesion, the healthy bone of the whole spine
and optionally each vertebra (`extraction.per_vertebra`). One CSV per exam is written to `results/features/`
(finished exams are skipped on the next run) and all of them are merged into `results/features.csv`.
Broken iCloud duplicates such as `1-001 2.dcm` are ignored. To try it on a few exams first, set
`patients: [Myel_005]` and `extraction.max_lesions: 3`.

### Input check (`inventory.csv`)

`python run.py --config config.yaml --check` (and the first step of a full run) reads only the DICOM headers
and writes `results/inventory.csv`: one row per exam × reconstruction with the series UID, number of slices,
slice spacing, missing slices, whether the masks have the same axes as the image and how much of the spine
mask lies inside the image, the number of lesions (all and above `roi.lesion_min_volume_mm3`), the link to the
clinical tables, which outputs already exist, and a status `ok` / `warning` / `error` with the reason.

### Perturbations and robustness (RQ1)

With `robustness.extract_perturbations: true`, the extraction step also computes every ROI again with the
perturbations from `robustness.perturbations`: the mask eroded and dilated by one voxel, and resampling to
other voxel sizes (0.8 mm and 1.5 mm). They are saved to `results/perturbations/<exam>_<reconstruction>.csv`
(column `perturbation`) and merged into `results/perturbations.csv`. When the original features of an exam
already exist, only the perturbations are computed. `extraction.workers` runs several exams in parallel
(each worker needs several GB of RAM).

```bash
python run.py --config config.yaml --step extract      # features + perturbations
python run.py --config config.yaml --step robustness   # ICC, robust and non-redundant features
```

The robustness step computes, for every reconstruction, ROI type and feature, the ICC (`robustness.icc_type`,
default ICC(2,1)) with its confidence interval, separately for the mask perturbations (original, eroded,
dilated) and the resampling perturbations (1.0, 0.8, 1.5 mm). A feature is robust when the lower bound of the
CI is at least `robustness.icc_threshold` in both groups. Robust features are then sorted by this lower bound
and a feature is kept only if its absolute Spearman correlation with every already kept feature is at most
`robustness.redundancy_threshold`. Outputs in `results/robustness/`: `icc.csv`, `features.csv`
(columns `robust`, `selected`, `redundant_with`), `summary.csv` and `summary_by_class.csv`.

### Metal implants

Vertebrae with metal implants are found automatically and left out of the healthy bone. No list of
patients is needed. The search runs before the extraction, or on its own:

```bash
python run.py --config config.yaml --step implants
```

Metal is every voxel at or above `implants.threshold` in the reconstruction `implants.reconstruction`.
A vertebra is excluded when at least `implants.min_voxels` metal voxels lie inside its mask, or when it lies
between two such vertebrae joined by the same metal object (screws and a rod). Thin rods look darker, so
the parts are joined through voxels at or above the lower `implants.join_threshold`. The result is
`results/implants.csv`, and `results/implants/<exam>.png` shows every spine with an implant for a visual check.

The default threshold is meant for calcium suppression 100, where dense bone is dark. For another
reconstruction, set both thresholds so that they lie above the densest bone. Other vertebrae can be
excluded by hand in `exclude_vertebrae`. Lesions are not affected. Feature files that already exist are not
recomputed when the excluded vertebrae change; move them away first.

To compare a result with a reference CSV:

```bash
python scripts/compare_features.py results/features/Myel_005_VMI40.csv reference_Myel_005_VMI40.csv
```

## Tests

```bash
pytest
```

## Citation

If you use this code, please cite the dataset (Nohel et al., *Scientific Data*, 2026) and PyRadiomics
(van Griethuysen et al., *Cancer Research*, 2017).

## License

MIT
