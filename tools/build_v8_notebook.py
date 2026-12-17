# Builds notebooks/fides-onc-final-v8.ipynb from notebooks/fides-onc-final-v7.ipynb plus the Section 15 cells in src/v8_cells/.
# Usage (from the repository root): python tools/build_v8_notebook.py
import json, os, sys, uuid
import nbformat

here = os.path.dirname(os.path.abspath(__file__))
root = os.path.join(here, "..")
cells = os.path.join(root, "src", "v8_cells")
src_nb = os.path.join(root, "notebooks", "fides-onc-final-v7.ipynb")
dst_nb = os.path.join(root, "notebooks", "fides-onc-final-v8.ipynb")
nb = nbformat.read(src_nb, as_version=4)

def md(text):
    c = nbformat.v4.new_markdown_cell(text); c["id"] = uuid.uuid4().hex[:12]; return c
def code(fname):
    c = nbformat.v4.new_code_cell(open(os.path.join(cells, fname), encoding="utf-8").read().rstrip() + "\n")
    c["id"] = uuid.uuid4().hex[:12]; return c

intro = """## 15. Pre-submission extensions (v8)

Four analyses added before submission. No earlier cell is changed, so every number from Sections 1-12
reproduces exactly (15.2 prints a check against the multi-seed table).

- **15.1 Fold-internal preprocessing.** Median imputation and z-scoring fitted on the training patients of
  each Leave-Sites-Out fold only; CoxPH, XGB-clinical, XGB+PCA and the deep model re-run. Plus a random
  survival forest as a non-linear clinical-only baseline.
- **15.2 Architectures (SwAV features).** Image-free deep model (clinical MLP, DeepSurv-style), mean pooling,
  gated attention MIL (ABMIL) and the paper's cross-attention model. Same hyperparameter grid and nested
  site-grouped search as Section 7, five seeds each, patient-level **and site-level** paired bootstrap against
  CoxPH-clinical (this gives site-level p-values for all five seeds of the paper's model).
- **15.3 Foundation encoder.** The same patches (same selection, filter and stain normalisation) re-embedded
  with a pathology foundation model (`V8_FM`, default Phikon-v2), then XGB+PCA, mean pooling, ABMIL and
  cross-attention as in 15.2.
- **15.4 Semi-synthetic positive control.** Real patients and features, simulated outcomes with a known image
  effect (global or single-patch signal, 14% or 50% events) plus a null scenario. Tests whether the audit
  *passes* fusion when the images carry signal, and whether attention entropy drops when the signal sits in
  one patch.

Settings are at the top of 15.0. Measured run time on a GPU T4: 15.1-15.2 about 20 minutes, the one-time
Phikon-v2 extraction about 4 hours (cached), 15.3b and 15.4 under an hour. Every result table is rewritten as it grows, so a run that
stops early still leaves partial `v8_*.csv` files in the results zip.
"""

new_cells = [
    md(intro), code("c1_setup.py"),
    md("### 15.1 Fold-internal preprocessing and a random survival forest"), code("c2_foldinternal.py"),
    md("### 15.2 Architecture comparison on the SwAV features"), code("c3_architectures.py"),
    md("### 15.3 Foundation-model features\nTo use UNI or H-optimus-0 instead of Phikon-v2, request access on "
       "Hugging Face, add a Kaggle secret named `HF_TOKEN`, and set `V8_FM` in 15.0."),
    code("c4_fm_extract.py"), code("c5_fm_compare.py"),
    md("### 15.4 Semi-synthetic positive control"), code("c6_positive_control.py"),
    md("### 15.5 Summary"), code("c7_summary.py"),
]

# cache-restore cell right after the configuration cell that defines RESULTS_DIR
cfg = next(i for i, c in enumerate(nb.cells) if c.cell_type == "code" and 'RESULTS_DIR = "results_final"' in c.source)
nb.cells[cfg + 1:cfg + 1] = [md("### Re-use cached patch features (v8)\nIf an earlier run's results are attached as an "
                                "input, the slow feature extractions are skipped."), code("c0_restore_cache.py")]

# insert before "## 13. Results Summary & Limitations"
pos = next(i for i, c in enumerate(nb.cells) if c.cell_type == "markdown" and c.source.startswith("## 13. Results Summary"))
nb.cells[pos:pos] = new_cells

# run-notes cell: add the v8 note
c1 = nb.cells[1]
assert "**v7 additions:**" in c1.source
c1.source = c1.source.replace(
    "**v7 additions:**",
    "**v8 additions:** Section 15 (fold-internal preprocessing, RSF, four deep architectures over five seeds, "
    "a foundation-model encoder, and a semi-synthetic positive control). About 1 hour extra on a T4 plus about 4 hours "
    "for the one-time Phikon-v2 extraction; "
    "Internet must be on. New outputs are the `v8_*.csv/json` files in the results zip.\n\n"
    "**Avoid the 12 h timeout (important):** the three patch-feature extractions (SwAV, 128-patch sensitivity, "
    "Phikon-v2) take about 11.5 h in total. Attach the results of an earlier run as an input (right panel: "
    "**Add Input**, then either your own earlier notebook version's output, or the downloaded results zip "
    "uploaded as a private dataset). The cell after the configuration cell copies every `wsi_bags_*.npz` it "
    "finds under `/kaggle/input` and the extractions are skipped; the full run then takes about 1.5-2 h.\n\n"
    "**v7 additions:**")

old_claim = "A committed GPU run completes comfortably within the window."
assert old_claim in c1.source
c1.source = c1.source.replace(old_claim, "Without the caches, the full v8 notebook does NOT fit in the 12 h window "
                              "(see the timeout note above).")

for c in nb.cells:
    if c.cell_type == "code":
        c.outputs, c.execution_count = [], None
nbformat.validate(nb)
nbformat.write(nb, dst_nb)
print("wrote", os.path.abspath(dst_nb), "cells:", len(nb.cells))
