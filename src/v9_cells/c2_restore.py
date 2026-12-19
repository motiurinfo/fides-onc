# Re-use feature caches and extraction checkpoints from an earlier run of this notebook.
# Attach the earlier version's output as an input ("Add Input -> Your Work -> this notebook").
# Also picks up the v8 Phikon-v2 32-patch cache if attached, for a reproducibility check.
_found = sorted(set(glob.glob("/kaggle/input/**/v9_bags_*.npz", recursive=True)
                    + glob.glob("/kaggle/input/**/v9_ckpt_*.npz", recursive=True)
                    + glob.glob("/kaggle/input/**/v9_ckpt_*.json", recursive=True)
                    + glob.glob("/kaggle/input/**/wsi_bags_FM-phikon_v2_sn1_tf1_p32.npz", recursive=True)
                    + glob.glob("/kaggle/input/**/TCGA-CDR-SupplementalTableS1.xlsx", recursive=True)
                    # results of an audit finished in an earlier run (it is not repeated)
                    + [f for f in glob.glob("/kaggle/input/**/v9_*.*", recursive=True)
                       if f.endswith((".csv", ".json")) and "all_summaries" not in f and "manifest" not in f]))
for _src in _found:
    _dst = os.path.join(RESULTS_DIR, os.path.basename(_src))
    if not os.path.exists(_dst):
        shutil.copy(_src, _dst)
        print(f"restored: {_src} ({os.path.getsize(_dst) / 1e6:.0f} MB)")
if not _found:
    print("No earlier caches attached: features are extracted in this run.")

# What this run will do
GBM_DONE = all(os.path.exists(os.path.join(RESULTS_DIR, f"v9_gbmlgg_{f}")) for f in ("summary.csv", "cohort.json"))
print("\nGlioma:", "finished in an earlier run, skipped (no GDC access needed)" if GBM_DONE else
      "NOT found in the attached inputs, will be run from the start or from its checkpoint (needs GDC)")
_b = os.path.join(RESULTS_DIR, f"v9_bags_brca_{FM_NAME}_p{BRCA_MAX_PATCHES}.npz")
_c = os.path.join(RESULTS_DIR, f"v9_ckpt_brca_{FM_NAME}_p{BRCA_MAX_PATCHES}.npz")
if os.path.exists(_b):
    print("BRCA 256 patches: features complete, only the audit is left")
elif os.path.exists(_c):
    with np.load(_c) as _z:
        print(f"BRCA 256 patches: resumes at {int(_z['done'].sum())}/{len(_z['done'])} patients")
else:
    print("BRCA 256 patches: NO checkpoint found, starts from patient 0. If you meant to resume, stop this run "
          "and attach the output of the earlier v9 version as an input.")
