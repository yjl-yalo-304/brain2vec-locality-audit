# How local are frozen brain MRI features?

This is research code for auditing the spatial sensitivity and regional PET associations of frozen [Brain2Vec](https://github.com/CBICA/Brain2Vec) features. It uses the original encoder and model weights. The audit pairs a local edit with a remote anatomical control, follows the response through a reference-based scalar score and measures incremental value on held-out participants. All endpoints are observational. Do not use this software for clinical decisions.

## Quick test

Use Python 3.11 and a compatible PyTorch build. From this directory run

```bash
python -m pip install -r requirements.txt
python -m unittest -v test_pipeline test_audit
```

The eight fast tests use artificial arrays and tables. They check the storage-axis invariance, complementary mask coverage, grid indexing, the leave-person-out reference, inference on artificial outcomes, the crossed response formula, texture calculations and paired bootstrap comparisons. No neuroimaging dataset or model file is required for these tests.

## Reproduction with authorized inputs

Obtain data separately under the applicable [ADNI data access agreement](https://adni.loni.usc.edu/data-samples/adni-data/). Neither data nor derived participant outputs are redistributed. Install FSL FLIRT and obtain the upstream Brain2Vec repository, its template and its released safetensors checkpoint under their own terms. The expected files relative to the upstream checkout are `registration/img_template.nii.gz` and `weights/brain2vec.safetensors`. The model factory is `brain2vec_base_patch8_dec512d8b`. Use an isolated directory and copy `config.example.json` to `config.json`. Replace example locations with private paths. The two SHA-256 checks pin the template and checkpoint. The reference environment used PyTorch 2.11, timm 1.0.32, TorchIO 1.2.1 and FSL 6.0.7.3.

### Tables

- Place a private UTF-8 CSV named `tau_all_visits.csv` in the configured manifest directory. Columns are `subject,pet_id,t1_id,age,sex,diagnosis,split,pet_date,t1_date,gap_days,t1_path,tracer,visit_order,ref_candidate`. Provide unique image IDs of the form I followed by digits. For FTP pairs with absolute interval at most 30 days, order each subject by PET date, interval, PET ID and T1 ID and number visits starting at one. Keep train, val and test assignments disjoint by subject. Reference candidates are exactly first visits in train with diagnosis NC. Set the Boolean column accordingly. Use ISO dates and consistent sex coding.
- Provide `pilot30_T1_only.csv` with subject, t1_id and t1_path. From the ordered training index table sample ten rows without replacement per diagnosis NC, MCI and AD using pandas random states 20261213, 20261214 and 20261215. Concatenate in that order and shuffle with 20261213. Never select by PET outcome.
- In the configured paired-table directory supply `tau.xlsx` with columns `Subject,T1 ID,PET ID,META_TEMPORAL_SUVR` for the optional global endpoint. Supply `amyloid.xlsx` with `Subject,T1 ID,PET ID,T1 path,Sex,Age,Local tracer,PET-MRI时间差(天),Centiloids` in its first sheet. The interval column is in days. Include at most one AV45 or FBB pair per subject. Keep subject keys consistent across tracers.
- Each ROI CSV needs `subject,pet_id,t1_id,tracer,roi,left_label,right_label,mean_suvr,pet_coverage,roi_status`. See REGIONS in common.py for six bilateral label pairs. One row per visit and ROI is required. Use finite nonzero PET voxels and count-weight the two hemispheres, requiring signal in both. Coverage is usable voxels divided by mapped ROI voxels. Valid statuses are `ok` and `partial_pet_coverage`. Supply upstream SUVR maps in their original units when generating these tables. Do not substitute scaled display images. No subject-level split file is included, so numerical reproduction requires the original authorized manifests.

### Volumes and execution

For each scan the parent directory of t1_path must be named by t1_id and contain T1_brain_native.nii.gz and T1_brain_mask_native.nii.gz. Supply synthseg_native_1mm.nii.gz under the branch-specific segmentation directory followed by the same t1_id. Preserve native spatial metadata. The mask volume is a brain size proxy. It is not validated intracranial volume.

```bash
python run.py smoke
python test_model.py
# Inside a GPU allocation with enough CPU threads, memory and private scratch
WORKERS=2 bash reproduce.sh
```

The entire workflow requires substantial disk space and compute. Use a fresh private output directory. Keep it outside version control. The scripts save per-scan outputs and private logs. The pilot must pass the geometric and numerical gate before expansion. Review the local overlays, registration and PET provenance separately. Use a fresh cache when upstream data, weights or preprocessing change.

## Complementary masking

The original inference script extracts a CLS vector with zero masking. We retain the complete-volume pass as a comparator. In the masked arm, each view hides 75% of the 4096 positions. A fixed random partition into four disjoint visible sets provides exactly one visible observation per position. The official ground-truth masking interface applies its fraction to the supplied mask. Hiding all of a 75% mask therefore means setting that API fraction to 1.0. The code asserts the actual hidden count and restored ordering. This arm is a study-specific extension of the frozen encoder.

Run masked.py after the corresponding complete-volume cache exists, starting with the pilot. Masked outputs live under a separate mask75 directory. Keep both sets private. The paired evaluation script reports a held-out prediction difference and Holm-adjusted tests across the two settings. The original projection analysis and decoder probe use the complete-volume feature branch. The post hoc training-pilot follow-up repeats the projection analysis with masks and quantifies the change in nuisance sensitivity after subtracting the fitted remote component. Neither its slope nor the prediction panel was retuned. The optional upstream audit checks physical axis signs for T1-to-template matrices alongside the native brain files. It does not certify PET registration.

## Analysis map

- encoder.py restores the token permutation at zero masking. imaging.py matches storage axes without changing world coordinates, applies a 12-parameter affine with a 30-degree search in each direction, checks anatomical ordering on all three axes and resizes images and labels together. parallel_run.py bounds concurrent registrations while serializing GPU use.
- features.py and score_many.py compute position-specific angular deviations relative to training controls. An overlapping participant is removed from their reference even for another visit or tracer.
- experiments.py and crossed.py implement dose sweeps, translation and noise controls, a crossed localization assay, and masked decoder probes. For a two-by-two response matrix with edit site indexing rows and readout site indexing columns, the localization statistic is half the log base two of the diagonal product divided by the off-diagonal product. The rows and columns use the same anatomical ordering.
- analysis.py evaluates a fixed middle temporal endpoint, negative anatomical control, exploratory families, repeated visits and tracer strata. benchmark.py computes four T1 co-occurrence features directly from resampled scans, fits the matched training models and bootstraps paired evaluation errors. Its prediction.csv provides the complete comparator panel, even when the original PET tables have no texture columns. summarize.py reports aggregate flow and diagnostic summaries.
- The main feature is layer six mean deviation. Model selection on test results is outside the protocol. The implementation evaluates association and feature validity. A response to an imposed intensity change is insufficient evidence for pathology specificity.

## References

Maggioros et al., [Brain2Vec](https://arxiv.org/abs/2610.28411). He et al., [Masked Autoencoders Are Scalable Vision Learners](https://doi.org/10.1109/CVPR52688.2022.01553). Defard et al., [PaDiM](https://arxiv.org/abs/2011.08785). The research workflow used [ARIS](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep). No third-party model implementation is bundled.
