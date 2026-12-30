# Data (not included)

This folder stays empty in the repository. Everything placed here is ignored by git.

The analyses need the following local files, which come from the 1Florida ADRC under its data use agreement:

- `pet/<scan>.nii`: PET volumes registered to each participant's T1-weighted MRI (FSL FLIRT) in FreeSurfer's 1-mm conformed space.
- `mri/<subject>/mri/aparc+aseg.nii`: FreeSurfer 6 segmentation for each MRI.
- `0_ms_data.csv`: one row per PET–MRI pair, with a scan key, participant ID, MRI and PET dates, tracer, and the visual read (`Visual_Read_1`).
- The ADRC clinical export used in step 6 (Centiloid, plasma pTau217, diagnosis and demographics).
- `exclusion_list.txt`: keys of scans excluded for corrupted files or failed registration.
- `region_mapping.csv`: FreeSurfer label numbers and names (from `FreeSurferColorLUT.txt`).

The intermediate files (`1_starting_data.csv`, `2_modular_wide.csv`, `3_ultimate_wide.csv`, `4_Merged_All_NWSI_Data.csv`) are written by the notebooks.
