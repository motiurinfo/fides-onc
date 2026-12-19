# Builds fides-onc-v9-second-cohort.ipynb: a standalone notebook whose model, training and test code is
# copied verbatim from fides-onc-final-v8.ipynb (and the v8 cell files), plus the v9 cells in this folder.
import json, os, sys, uuid
import nbformat

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
here = os.path.join(root, "src", "v9_cells")
v8_nb = nbformat.read(os.path.join(root, "notebooks", "fides-onc-final-v8.ipynb"), as_version=4)
v8_dir = os.path.join(root, "src", "v8_cells")
dst_nb = os.path.join(root, "notebooks", "fides-onc-v9-second-cohort.ipynb")

def cell_src(start):
    hits = [c.source for c in v8_nb.cells if c.cell_type == "code" and c.source.lstrip().startswith(start)]
    assert len(hits) == 1, (start, len(hits)); return hits[0]

def upto(src, marker):
    assert marker in src, marker; return src[:src.index(marker)].rstrip() + "\n"

def only_def(src, name):
    i = src.index(f"def {name}(")
    j = src.find("\n\n", i)                        # a def ends at the first blank line in these cells
    return src[i:j if j > 0 else len(src)].rstrip() + "\n"

parts = [
    "# ---- Copied verbatim from fides-onc-final-v8.ipynb (do not edit here) ----",
    "# Section 1: clinical preprocessing (BRCA)",
    upto(cell_src('CSV_PATH = "/kaggle/input'), "df_raw = pd.read_csv(CSV_PATH)").split("\n", 2)[2],
    "# Section 2: tissue filter and Macenko stain normalisation",
    cell_src("def tissue_fraction("),
    "# Section 3: patient folder listing",
    only_def(cell_src("MAX_PATCHES = 32"), "_list_patient_dirs"),
    "# Section 5: classical baselines",
    upto(cell_src("def fit_wsi_pca("), "y_xgb_full = "),
    "# Section 6: deep model",
    cell_src("class ClinicalEncoder("),
    "# Section 7: hyperparameter grid",
    upto(cell_src("GRID = ["), 'print(f"Hyperparameter grid size'),
    "# Section 9: attention entropy",
    only_def(cell_src("def normalized_entropy("), "normalized_entropy"),
    "# Section 15.0 (v8): architectures, training loop, paired tests",
    open(os.path.join(v8_dir, "c1_setup.py"), encoding="utf-8").read(),
    "# Section 15.3a (v8): foundation encoders",
    upto(open(os.path.join(v8_dir, "c4_fm_extract.py"), encoding="utf-8").read(), "def extract_fm_bags("),
]
common = "\n\n".join(p.rstrip() for p in parts) + "\n"
# the first two lines of the clinical cell are the BRCA paths; c1 of v9 defines them instead
assert "def preprocess_clinical(" in common and "WSI_DIR  =" not in common.split("def preprocess_clinical(")[0]

def md(text):
    c = nbformat.v4.new_markdown_cell(text); c["id"] = uuid.uuid4().hex[:12]; return c
def code_text(text):
    c = nbformat.v4.new_code_cell(text.rstrip() + "\n"); c["id"] = uuid.uuid4().hex[:12]; return c
def code(fname):
    return code_text(open(os.path.join(here, fname), encoding="utf-8").read())

intro = """# FIDES-Onc v9: a second cohort (TCGA glioma) and more patches per patient (BRCA)

Two analyses requested before submission to *Scientific Reports*, with the paper's code unchanged
(models, training loop, nested site-grouped search, paired patient- and site-level bootstrap are copied
verbatim from the v8 notebook):

1. **Second cohort: TCGA glioma (GBM + LGG).** Overall survival from the TCGA Pan-Cancer Clinical Data
   Resource (TCGA-CDR), clinical features known at diagnosis (age, sex, race, histological type, WHO grade),
   one diagnostic slide per patient read from the public GDC server with byte-range requests (only the
   thumbnail and the sampled tiles are downloaded). 876 patients with a slide, 445 deaths (51%), 41 tissue
   source sites. Up to 256 tissue patches per patient at ~20x, Phikon-v2 features. Full audit:
   standard CV vs Leave-Sites-Out, CoxPH-clinical, XGB-clinical, XGB+PCA, image-free network, mean pooling,
   ABMIL and cross-attention (5 seeds each), attention entropy.
2. **BRCA with up to 256 patches per patient** (Phikon-v2), same patient order and patch order as v8, then
   mean pooling, ABMIL and cross-attention against CoxPH-clinical.

## How to run
1. Settings -> Accelerator **GPU T4 x2**; **Internet on**.
2. Add the input dataset used by the main notebook: `jmalagontorres/tcga-brca-survival-analysis`.
   Optional: attach the v8 notebook's output to check that the first 32 patches match the paper's.
3. **Save Version -> Save & Run All (Commit)**.
4. If a run reaches the time limit during feature extraction, it saves a checkpoint. Attach that version's
   output as an input (Add Input -> Your Work -> this notebook) and run again: it resumes where it stopped.
5. Download `fides_onc_v9_results.zip` from the output.

**Run time (estimates).** Glioma feature extraction about 2 h (measured locally: 12 slides x 32 patches
in 100 s with 12 parallel readers; each GDC request takes about 1 s), glioma audit about 1 h, BRCA 256-patch
extraction several hours (the v8 32-patch extraction took about 4 h; patch loading now runs in parallel),
BRCA audit about 1 h. The whole notebook may therefore need **two committed runs**: the first stops feature
extraction at 9.5 h and saves a checkpoint, the second (with the first run's output attached) resumes and
re-uses every finished analysis. Progress and an estimate of the remaining time are printed every 100 patients.

**Before trusting the numbers, check:** the glioma log line `GBM+LGG: ... patients` (about 876 patients,
about 445 events, 41 sites), the `status` counts after extraction (almost all `ok`), and, if the v8 output
is attached, `v9_brca_check_vs_v8.json` (median cosine close to 1 means the first 32 BRCA patches are the
paper's patches).
"""

cells = [md(intro), code("c1_setup.py"), code("c2_restore.py"),
         md("## Shared code from the v8 notebook (verbatim)"), code_text(common),
         md("## Reading slides from the GDC server"), code("c3_gdc_reader.py"),
         md("## Patch embedding with checkpoints"), code("c4_extract.py"),
         md("## The audit for one cohort"), code("c5_audit.py"),
         md("## 1. Second cohort: TCGA glioma (GBM + LGG)"), code("c6_gbmlgg.py"),
         md("## 2. BRCA with up to 256 patches per patient"), code("c7_brca_p256.py"),
         md("## Summary and results bundle"), code("c8_summary.py")]
nb = nbformat.v4.new_notebook()
nb.cells = cells
nb.metadata = v8_nb.metadata
nbformat.validate(nb)
nbformat.write(nb, dst_nb)
print(f"wrote {dst_nb}: {len(cells)} cells")
if "--emit-py" in sys.argv:   # plain script for local smoke tests (shell lines removed)
    src = "\n\n".join(c.source for c in cells if c.cell_type == "code")
    src = "\n".join(l for l in src.split("\n") if not l.startswith("!"))
    open(sys.argv[sys.argv.index("--emit-py") + 1], "w", encoding="utf-8").write(src)
