# Local T1 representations and regional PET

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
