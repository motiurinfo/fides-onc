# FIDES-Onc

**Fusion Integrity Diagnostics and Evidence Standard for Oncology**: a three-part audit for
multimodal (whole-slide image + clinical) survival models, and its application to TCGA-BRCA.

Code and results for the paper *"A Clinical-Only Survival Model Matches Deep Multimodal Fusion for
Breast Cancer Prognosis under Site-Aware Evaluation"* (Rahman, Uddin and Gaber; submitted to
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

No run was significantly better than CoxPH-clinical.

**Semi-synthetic positive control** (real patients and features, simulated outcome with a planted
image effect, 3 replicates per scenario): the audit passed no fusion model when the images carried
no signal (0/9). With a planted effect worth about 0.07 C-index points it passed fusion in 5/18
runs at the cohort's 14% event rate and in 13/18 at 50%. Attention entropy stayed at or above
0.99 in every scenario.

![Fig. 4](figures/fig_v8_extensions.png)

## Repository layout
| Path | Contents |
|---|---|
| `notebooks/fides-onc-final-v8.ipynb` | The full analysis notebook (Kaggle), without outputs |
| `notebooks/executed/fides-onc-final-v8_run-2026-12-16.ipynb` | The run reported in the paper, with all outputs |
| `notebooks/fides-onc-final-v7.ipynb` | Sections 1–14 (the base the v8 notebook is built from) |
| `src/v8_cells/` | Source of the Section 15 cells (cache reuse, fold-internal preprocessing, architectures, foundation encoder, positive control, summary). They are notebook cells, not a standalone package: they use variables defined earlier in the notebook. |
| `tools/build_v8_notebook.py` | Rebuilds the v8 notebook from the v7 notebook and `src/v8_cells/` |
| `results/` | Every CSV/JSON/PNG the run wrote (`v8_*` files are the Section 15 analyses) |
| `figures/make_fig_v8_extensions.py` | Draws Fig. 4 from `results/` |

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

To regenerate the figure locally: `python figures/make_fig_v8_extensions.py results figures/fig_v8_extensions.png`.

**Exact reproduction needs `scikit-learn==1.8.0`**: `GroupKFold` assigns sites to folds
differently in later versions. The run used Python 3.12.13, PyTorch 2.10.0+cu128, NumPy 2.4.6,
pandas 2.3.3, XGBoost 3.2.0, lifelines 0.30.3 and scikit-learn 1.8.0 (see
`results/reproducibility_manifest.json` and `requirements.txt`). All seeds are fixed and
deterministic algorithms are on; two independent runs gave identical result files.

## Data, weights and licences
- The clinical data and patch images come from The Cancer Genome Atlas via the Kaggle dataset above.
  This repository contains no patient-level data, only aggregate results.
- SwAV ResNet-50 weights: Lunit `benchmark-ssl-pathology` (research, non-commercial licence),
  downloaded by the notebook.
- Phikon-v2 weights: Owkin, Hugging Face `owkin/phikon-v2`, downloaded by the notebook; see its
  model card for licence terms.
- The code in this repository is released under the MIT licence (`LICENSE`).

## Citation
See `CITATION.cff`. Please cite the paper once it is published.
