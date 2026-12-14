# Local interventions on block-3 tokens

This extension follows the [layer and descriptor study](https://github.com/yjl-yalo-304/brain2vec-locality-audit/tree/cf060c475bb14ad1c168b6d119c5e1b81a178661). The MRI-only intervention probes two post hoc targets, hippocampus and precuneus, in the same FTP validation group. All earlier workflows remain available below. The original workflow script does not automatically launch these additional experiments.

After completing the original adaptation, extraction and scoring steps with an authorized study, use the same private configuration and frozen cache. Run the following from this checkout. The first script requires a CUDA allocation. The last two only summarize existing reconstructions.

~~~sh
python -m unittest -v test_d3 test_layers test_methods test_grid
python -u d3edit.py
python -u d3report.py
python -u d3seams.py
~~~

The D3 protocol expects 259 NC reference and 65 validation subjects. Start with a fresh d3edit output directory. The script resumes existing cases only under the same configuration, so keep inputs and code immutable. Alternating masked sets leave visible ROI tokens available for direct norm-preserving rotations. The two reconstructions are combined only at hidden positions. Re-encoding measures how much of the angular direction survived decoding. The random control rotates by the same angle orthogonal to both the token and the reference. The third script compares within-patch and cross-boundary contributions to co-occurrence contrast.

All files under the output tree are private by default. The two regional folders store sparse predicted patch arrays and indices per scan. To recover the entire image locally under authorized access, call d3report.paste with the original aligned array, the saved idx and one row of pred. The doses are ordered as in d3edit.DOSE. The last two entries are random-axis controls. Group summaries in d3edit/group are for internal review. No outputs, images, trained weights or participant information are included in the public release. The decoder experiment is descriptive, does not estimate clinical effects, and uses fixed segmentations.

# Reading MRI information across layers and descriptors

This extension reuses the locked T1-only adaptation and adds two analyses. Fixed training-occupancy masks pool 768-channel vectors at each depth. Linear probes test how well these vectors recover five MRI properties compared to nuisance variables alone and to the same-layer whole-grid vector. In parallel, paired HC3 contrasts compare signed PET slopes for D, H and J within each depth, and depths within each descriptor. All analyses are exploratory.

## Running the extension

If you already completed the [earlier workflow](https://github.com/yjl-yalo-304/brain2vec-locality-audit/tree/59e8e6e6f0bf098c16a0f023b62158809f3977c2), reuse that checkout's private configuration and unchanged caches. Otherwise follow the instructions below for the original computation before running the additional commands. The original workflow.sh stops after the previous study. From the current source directory with the same environment, use the following steps in an authorized compute allocation.

~~~sh
python -m unittest -v test_methods test_grid test_layers
python -u layer_inputs.py
python -u layerstudy.py
~~~

Keep the entire output tree private. The extension writes beneath the layers subdirectory of the configured output. Use a fresh extension directory for each experiment. The input script skips existing intermediate files to permit recovery from interruption. Pooling is independent of individual test segmentations. Amyloid analyses exclude everyone appearing at any tau visit. The four group tables are probe.csv, pair.csv, phenotype.csv and adjusted.csv. Other arrays and prediction tables are private. Do not publish them.

- Probe estimates are out-of-sample R-squared. Gains compare the first fit to its baseline, with a 3,000-resample paired interval. A two-sided paired loss test and Benjamini-Hochberg adjustment cover 90 comparisons per family. Only validation error selects regularization. Decodability does not imply an exclusive function or clinical utility.
- Pair uses the common eligible sample across D, H and J at all depths. Contrasts are differences of slopes in standardized predictor units, with paired influence contributions and separate corrections for layer and descriptor comparisons.
- Phenotype gives partial Pearson correlations conditioning on age, sex and brain-mask volume. Adjusted adds local tissue and co-occurrence measurements to the regional PET models. These differ in purpose and sample definition from the earlier training Spearman table.

## Original adaptation and regional PET analysis

This branch contains an MRI-only adaptation workflow for [Brain2Vec](https://github.com/CBICA/Brain2Vec). It measures how far local tokens depart from a reference, how uneven the departures are and how they differ between adjacent positions. Regional PET is joined after extraction. All statistical tests are exploratory. The test partition had been used in a previous study. The public repository contains code only. No patient data, manifests, checkpoints or participant outputs are included.

### Test with artificial inputs

Use Python 3.11, an isolated environment and a CUDA-compatible PyTorch installation for training. Install requirements and run the CPU tests from this directory.

```sh
python -m pip install -r requirements.txt
python -m unittest -v test_methods test_grid
```

Tests include spatial recovery after shuffling, reference exclusion, HC3 calculations, co-occurrence, neighborhood geometry, multiplicity and an end-to-end synthetic regression grid. The synthetic cases exercise software only.

### Authorized inputs

Access [ADNI](https://adni.loni.usc.edu/data-samples/adni-data/) and the official template, model code and weights separately under their own terms. Supply the base-patch8 Brain2Vec checkpoint and the template matching the SHA-256 values in config.example.json. Maintain all private inputs and outputs outside the checkout. Exact numerical reproduction depends on the authorized scans, split assignments and original upstream SUVR processing.

Use [this pinned preprocessing version](https://github.com/yjl-yalo-304/brain2vec-locality-audit/tree/17daf0df95784ab8b3777a54f205a49766642035) in a separate directory. Follow **Tables** and **Volumes and execution** there to configure the scan and ROI tables, brain masks, skull-stripped T1 and SynthSeg labels. Here the two global endpoint spreadsheets are required. Include both `Summary SUVR` and `Centiloids` on the first amyloid sheet, and `META_TEMPORAL_SUVR` on the tau sheet. Use one amyloid row per participant. Ensure consistent person IDs across all scans. Check dates, sites, split integrity and binary sex coding in the source tables before use. Do not place PET outcomes in the training manifest.

In the pinned checkout, the following subset of preparation commands builds the requisite aligned cache. Use an allocated GPU, FLIRT and private storage. Inspect overlays before extending the pilot.

```sh
python run.py smoke
python run.py audit
python run.py preflight --cohort pilot
python run.py extract --cohort pilot
python run.py review
python run.py perturb --cohort pilot
python gate.py
python parallel_run.py equivalence index --workers 2
python parallel_run.py all abeta --workers 2
```

From the **finetuned** checkout, copy config.example.json to config.json. Set `cache_root` to the absolute path of the pinned checkout's private output directory. Use a fresh and distinct `output` folder. Keep all other inputs consistent. Each cached scan must have aligned T1 and segmentation volumes, metadata, and an NPZ with occupancy and native volumes. No earlier embeddings enter this experiment. Keep cache files immutable because the new study links to the two aligned images. Expect over 90 GB for the new token arrays alone for a study of this size. Account for additional space for the upstream cache and reconstructions.

### Run on one GPU

```sh
bash workflow.sh
```

- finetune.py starts each run from the released encoder and decoder. It checks participant overlap, samples 75% masks, evaluates fixed validation masks and saves updated weights using masked reconstruction error. The second learning rate was introduced after inspecting validation loss. Both rates are explicit in the replay script.
- adapt.py selects by retained validation loss, freezes the model, restores every token to its original position with the full input visible, and derives training-reference features. Run this entry point to score selected weights. Do not invoke score_many.py directly on adapted caches.
- associations.py checks scan and PET keys, fits regional and global models, tests paired depth differences and fits within-person models. The main amyloid arms exclude every tau participant.
- challenge.py evaluates traditional and learned MRI descriptors on identical samples, computes anatomical correlations and exports group summaries. The column icv_mm3 contains a native brain-mask proxy. It is not measured intracranial volume.
- probes.py evaluates controlled edits and decoder responses. The scalar D has no inherent signed image direction. A separate training-derived CLS direction is tested in validation cases.

Individual images, vectors, spreadsheets, reconstructions, logs and all private configuration must stay in the authorized environment. Check all outputs before sharing. The summary directory contains group statistics. The training histories, checkpoint hashes and split counts are separate. In the tables MTC is middle temporal, ERC entorhinal, HPC hippocampus, PCC isthmus cingulate, PRC precuneus and SFC superior frontal. D is mean departure, H its weighted dispersion, J an occupancy-weighted edge difference and G the global CLS departure. All are cross-sectional quantities unless visits are explicitly modeled.

No clinical use. Interpretation depends on registration, tissue mixing, the reference group and upstream PET processing.


The final script followup.py is explicitly post hoc. It revisits the two within-person findings using first and last visits, and checks hippocampal amyloid associations after controlling for summary SUVR and additional MRI measures. Neither the ten-test correction nor the previously used test sample removes selection bias.
