# FIDES-Onc

**Fusion Integrity Diagnostics and Evidence Standard for Oncology**: a three-part audit for
multimodal (whole-slide image + clinical) survival models, and its application to TCGA-BRCA and
TCGA glioma (GBM + LGG).

Code and results for the paper *"A Clinical-Only Survival Model Matches Deep Multimodal Fusion for
Breast Cancer and Glioma Prognosis under Site-Aware Evaluation"* (Rahman, Uddin and Gaber; submitted to
*Scientific Reports*).

## The audit
1. **Leave-Sites-Out cross-validation.** 5-fold `GroupKFold` over the 40 TCGA tissue source sites,
   so no institution is in both the training and the test data of a fold.
2. **Attention-entropy check.** Normalised Shannon entropy of the MIL attention weights per patient
   (1.0 = uniform pooling). It describes how a model pools patches. Our positive control shows
   that it is *not* evidence on its own that the images are uninformative.
3. **Paired bootstrap test** of the C-index difference against the best clinical-only model, on
   pooled out-of-fold predictions, resampling whole sites (primary) or patients.

## Main results (TCGA-BRCA, 1063 patients, 149 deaths, 40 sites)
Pooled Leave-Sites-Out C-index; reference: penalised CoxPH on clinical data, **0.700**.

| Patch features | Model | Pooled C (mean over 5 seeds) [range] | Runs significantly worse than CoxPH (site-level) |
|---|---|---|---|
| none | XGBoost, clinical | 0.648 | 1/1 |
| none | Deep, image-free | 0.675 [0.632, 0.690] | 1/5 |
| SwAV ResNet-50 | XGBoost + PCA | 0.656 | 0/1 |
| SwAV ResNet-50 | Deep, mean pooling | 0.628 [0.595, 0.671] | 3/5 |
| SwAV ResNet-50 | Deep, gated ABMIL | 0.640 [0.583, 0.716] | 3/5 |
| SwAV ResNet-50 | Deep, cross-attention | 0.625 [0.574, 0.673] | 4/5 |
| Phikon-v2 | XGBoost + PCA | 0.664 | 1/1 |
| Phikon-v2 | Deep, mean pooling | 0.667 [0.610, 0.694] | 1/5 |
| Phikon-v2 | Deep, gated ABMIL | 0.683 [0.648, 0.735] | 0/5 |
| Phikon-v2 | Deep, cross-attention | 0.670 [0.627, 0.696] | 1/5 |
| Phikon-v2, 256 patches | XGBoost + PCA | 0.668 | 0/1 |
| Phikon-v2, 256 patches | Deep, mean pooling | 0.670 [0.616, 0.704] | 2/5 |
| Phikon-v2, 256 patches | Deep, gated ABMIL | 0.693 [0.669, 0.709] | 0/5 |
| Phikon-v2, 256 patches | Deep, cross-attention | 0.665 [0.608, 0.707] | 1/5 |

Up to 32 patches per patient unless marked 256. No run was significantly better than CoxPH-clinical; with 256
patches, 6 of 15 deep runs were above it by at most 0.009 (site-level p > 0.7).

**Semi-synthetic positive control** (real patients and features, simulated outcome with a planted
image effect, 3 replicates per scenario): the audit passed no fusion model when the images carried
no signal (0/9). With a planted effect worth about 0.07 C-index points it passed fusion in 5/18
runs at the cohort's 14% event rate and in 13/18 at 50%. Attention entropy stayed at or above
0.99 in every scenario.

## Second cohort: TCGA glioma (GBM + LGG, 876 patients, 445 deaths, 41 sites)
Overall survival from the TCGA Pan-Cancer Clinical Data Resource; clinical features known at diagnosis
(age, sex, race, histological type, WHO grade 3); up to 256 Phikon-v2 patches per patient read from the
diagnostic slide on the public GDC server by byte-range requests (874 patients usable, median 256 patches).
Pooled Leave-Sites-Out C-index; reference CoxPH-clinical **0.798** (fold mean 0.799; 0.807 under standard CV).

| Patch features | Model | Pooled C (mean over 5 seeds) [range] | Runs significantly worse than CoxPH (site-level) |
|---|---|---|---|
| none | XGBoost, clinical | 0.779 | 1/1 |
| none | Deep, image-free | 0.779 [0.749, 0.789] | 5/5 |
| Phikon-v2 | XGBoost + PCA | 0.781 | 0/1 (p = 0.050) |
| Phikon-v2 | Deep, mean pooling | 0.764 [0.719, 0.780] | 4/5 |
| Phikon-v2 | Deep, gated ABMIL | 0.779 [0.773, 0.785] | 3/5 |
| Phikon-v2 | Deep, cross-attention | 0.760 [0.747, 0.774] | 5/5 |

No run was better than CoxPH-clinical. Adding the Phikon-v2 features to the same XGBoost model changed the
pooled C-index by +0.001 (site-level 95% interval [-0.021, 0.019], p = 0.87). Attention entropy was
0.999-1.000 for every attention run. The run (Kaggle T4, 9.7 h) is in
`notebooks/executed/fides-onc-v9-second-cohort_run-2026-12-17.ipynb` and its outputs in `results/v9/`.

![Results figure](figures/fig_results.png)

## BRCA with 256 patches per patient
The same notebook repeats the TCGA-BRCA analysis with up to 256 Phikon-v2 patches per patient (results in the
first table). Extraction needed about 14 h over two Kaggle runs; the second resumed from the checkpoint of the
first and is in `notebooks/executed/fides-onc-v9-second-cohort_run2-2026-12-19.ipynb`. Between the two runs only
download handling was changed (retries when the GDC server drops connections; a finished glioma part is skipped).
Models, folds and tests are unchanged.

## Repository layout
| Path | Contents |
|---|---|
| `notebooks/fides-onc-final-v8.ipynb` | The full analysis notebook (Kaggle), without outputs |
| `notebooks/executed/fides-onc-final-v8_run-2026-12-16.ipynb` | The run reported in the paper, with all outputs |
| `notebooks/fides-onc-v9-second-cohort.ipynb` | Second cohort (TCGA glioma) and BRCA with 256 patches; built by `tools/build_v9_notebook.py` from `src/v9_cells/` and the v8 code (copied verbatim) |
| `notebooks/executed/fides-onc-v9-second-cohort_run-2026-12-17.ipynb` | First run: the glioma results reported in the paper, with all outputs |
| `notebooks/executed/fides-onc-v9-second-cohort_run2-2026-12-19.ipynb` | Second run: BRCA with 256 patches, with all outputs |
| `notebooks/fides-onc-final-v7.ipynb` | Sections 1–14 (the base the v8 notebook is built from) |
| `src/v8_cells/` | Source of the Section 15 cells (cache reuse, fold-internal preprocessing, architectures, foundation encoder, positive control, summary). They are notebook cells, not a standalone package: they use variables defined earlier in the notebook. |
| `tools/build_v8_notebook.py` | Rebuilds the v8 notebook from the v7 notebook and `src/v8_cells/` |
| `results/` | Every CSV/JSON/PNG the v8 run wrote (`v8_*` files are the Section 15 analyses) |
| `results/v9/` | Results of the v9 notebook: `v9_gbmlgg_*` (glioma, including the per-patient clinical table and slide list) and `v9_brca_p256_*` (BRCA with 256 patches), with extraction logs |
| `figures/make_fig_results.py` | Draws the results figure (Fig. 3 of the paper) from `results/` and `results/v9/` |
| `figures/make_fig_v8_extensions.py` | Draws the earlier two-panel figure from `results/` |

## Reproducing the results
The notebook runs on Kaggle (GPU T4, Internet on) against the public dataset
[TCGA-BRCA Survival Analysis](https://www.kaggle.com/datasets/jmalagontorres/tcga-brca-survival-analysis).

1. Upload `notebooks/fides-onc-final-v8.ipynb` to Kaggle and add the dataset as an input.
2. Run it with **Save Version → Save & Run All (Commit)**.
3. The three patch-feature extractions take about 11.5 h on a T4 (SwAV about 4.3 h, the 128-patch
   check about 3.5 h, Phikon-v2 about 3.8 h), which is close to Kaggle's 12 h limit with
   everything else. They are cached as `results_final/wsi_bags_*.npz`. To skip them, attach the
   output of an earlier run as an input; the cell after the configuration cell copies any cached
   `wsi_bags_*.npz` it finds under `/kaggle/input`. With the caches the whole notebook takes about
   70 minutes.
4. Results are written to `results_final/` and bundled as `fides_onc_results.zip`.

To regenerate the figure locally: `python figures/make_fig_results.py results results/v9 figures/fig_results.png`.

The glioma notebook needs Internet access (GDC slide server and TCGA-CDR table) and a T4 GPU; reading and
embedding the glioma slides took 2.8 h and the glioma audit 25 min.

**Exact reproduction needs `scikit-learn==1.8.0`**: `GroupKFold` assigns sites to folds
differently in later versions. The run used Python 3.12.13, PyTorch 2.10.0+cu128, NumPy 2.4.6,
pandas 2.3.3, XGBoost 3.2.0, lifelines 0.30.3 and scikit-learn 1.8.0 (see
`results/reproducibility_manifest.json` and `requirements.txt`). All seeds are fixed and
deterministic algorithms are on; two independent runs gave identical result files.

## Data, weights and licences
- The BRCA clinical data and patch images come from The Cancer Genome Atlas via the Kaggle dataset above.
  The glioma slides come from the GDC portal (open access) and survival from the TCGA-CDR (Liu et al.,
  Cell 2018). Apart from `results/v9/v9_gbmlgg_patients.csv` (open-access, de-identified TCGA clinical
  fields and slide file names for the glioma patients used) and the per-patient extraction logs, this
  repository contains only aggregate results.
- SwAV ResNet-50 weights: Lunit `benchmark-ssl-pathology` (research, non-commercial licence),
  downloaded by the notebook.
- Phikon-v2 weights: Owkin, Hugging Face `owkin/phikon-v2`, downloaded by the notebook; see its
  model card for licence terms.
- The code in this repository is released under the MIT licence (`LICENSE`).

## Citation
See `CITATION.cff`. Please cite the paper once it is published.
