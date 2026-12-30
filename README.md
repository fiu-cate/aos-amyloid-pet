# Anatomically Optimized Skewness (AOS) for amyloid PET

Code for the manuscript:

> Adeyosoye M, et al. *Anatomically Optimized Histogram Skewness for Characterizing Regional Amyloid PET Heterogeneity in Alzheimer's Disease: An SVM-Guided Feature Selection Framework.* Frontiers in Aging Neuroscience (under review, manuscript 2062997).

AOS is the skewness of the PET voxel-intensity histogram pooled over a set of FreeSurfer regions chosen by greedy backward elimination with a linear SVM. Each region's raw moments (voxel count, sum, sum of squares, sum of cubes) are stored once, and because moments add across regions, the skewness of any combination of regions is computed exactly without reloading images.

**No participant data are included in this repository.** The analyses used 1Florida ADRC data, which are governed by a data use agreement and are available from the 1Florida ADRC on request. The code expects those files to be placed locally in `data/` (see `data/README.md`).

## Pipeline

| Step | Notebook | What it does |
|---|---|---|
| 1 | `notebooks/01_filter_cohort.ipynb` | Keeps florbetaben scans with a visual read, applies the exclusion list, and keeps the MRI closest to each PET visit |
| 2 | `notebooks/02_extract_regional_moments.ipynb` | Reads each PET volume and its FreeSurfer `aparc+aseg` labels and stores the raw moments of every region |
| 3 | `notebooks/03_regional_skewness_shift.ipynb` | Compares regional skewness between Aβ− and Aβ+ scans |
| 4 | `notebooks/04_greedy_region_selection.ipynb` | Completeness filter and greedy backward elimination with a linear SVM (C = 100) |
| 5 | `notebooks/05_compute_aos.ipynb` | Computes AOS for every scan from the selected regions' summed moments |
| 6 | `notebooks/06_merge_clinical_data.ipynb` | Merges imaging results with ADRC clinical and plasma pTau217 data |
| 7 | `notebooks/07_multimodal_feature_ranking.ipynb` | Exploratory in-sample ranking of one-, two- and three-feature SVM models |
| 8 | `notebooks/08_nested_cross_validation.ipynb` | Subject-grouped nested cross-validation (5 folds × 3 repeats), with region selection repeated inside each training fold |

The scripts in `revision_analyses/` produce the results in the Supplementary Material (AUCs with DeLong intervals, paired tests, calibration, pre-specified pTau217 models, the out-of-fold gray-zone analysis and the cohort summary). They write aggregate results only.

## Requirements

Python 3.10 or later and the packages in `requirements.txt`:

```
pip install -r requirements.txt
```

PET–MRI registration (FSL FLIRT) and FreeSurfer `recon-all` (version 6) are run beforehand and are not part of this repository.

## Running

1. Place the input files in `data/` as described in `data/README.md`, or set `AOS_DATA_ROOT` to the folder holding the images.
2. Run the notebooks in order from the `notebooks/` folder.
3. Run the revision analyses with `python revision_analyses/aos_revision_analyses.py`, then the two scripts that import it.

## Before committing

Run `python tools/check_no_data.py` before every commit. It fails if it finds data files, notebook outputs, or text that looks like a participant ID or scan date.

## License

MIT (see `LICENSE`).

## Contact

Micheal Adeyosoye, Center for Advanced Technology and Education, Florida International University.
