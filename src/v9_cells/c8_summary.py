# Summary of both analyses and the results bundle
import sklearn, sys, zipfile
parts = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(RESULTS_DIR, "v9_*_summary.csv")))]
if parts:
    allsum = pd.concat(parts, ignore_index=True)
    allsum.to_csv(os.path.join(RESULTS_DIR, "v9_all_summaries.csv"), index=False)
    print(allsum.round(4).to_string(index=False))
manifest = {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__,
            "pandas": pd.__version__, "sklearn": sklearn.__version__, "xgboost": xgb.__version__,
            "tifffile": tifffile.__version__, "seed": SEED, "seeds": SEEDS, "encoder": FM_NAME,
            "gbm_max_patches": GBM_MAX_PATCHES, "brca_max_patches": BRCA_MAX_PATCHES, "n_boot": N_BOOT,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "hours_used": hours_used()}
json.dump(manifest, open(os.path.join(RESULTS_DIR, "v9_manifest.json"), "w"), indent=2)
print(manifest)

out_dir = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
zip_path = os.path.join(out_dir, "fides_onc_v9_results.zip")
n = 0
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for root, _, files in os.walk(RESULTS_DIR):
        for fn in files:
            if fn.lower().endswith((".csv", ".json", ".png", ".txt")):
                fp = os.path.join(root, fn); z.write(fp, os.path.relpath(fp, RESULTS_DIR)); n += 1
print(f"Bundled {n} result files -> {zip_path}. Feature caches (.npz) stay in {RESULTS_DIR}/ of the version output.")
