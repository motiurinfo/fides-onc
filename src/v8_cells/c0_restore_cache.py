# Re-use patch-feature caches from an earlier run of this notebook (saves about 8 hours on a T4).
# Attach the earlier results as a Kaggle input: either "Add Input -> Your Work -> <this notebook>" (version
# output), or upload the downloaded results zip as a private dataset. Any wsi_bags_*.npz found under
# /kaggle/input is copied into results_final/, and the extraction cells then load it instead of re-embedding.
import glob, shutil
_cache_found = sorted(glob.glob("/kaggle/input/**/wsi_bags_*.npz", recursive=True))
for _src in _cache_found:
    _dst = os.path.join(RESULTS_DIR, os.path.basename(_src))
    if os.path.exists(_dst):
        print(f"cache already present: {_dst}")
    else:
        shutil.copy(_src, _dst)
        print(f"restored cache: {_src} -> {_dst} ({os.path.getsize(_dst) / 1e6:.0f} MB)")
_cache_expected = {"wsi_bags_SwAV_sn1_tf1_p32.npz": "SwAV extraction, about 4 h",
                   "wsi_bags_SwAV_p128_fold0test.npz": "128-patch sensitivity, about 3.5 h",
                   "wsi_bags_FM-phikon_v2_sn1_tf1_p32.npz": "Phikon-v2 extraction, about 4 h"}
_cache_missing = [f"{k} ({v})" for k, v in _cache_expected.items() if not os.path.exists(os.path.join(RESULTS_DIR, k))]
if _cache_missing:
    print("WARNING: no cache for:\n  " + "\n  ".join(_cache_missing) +
          "\nThese will be recomputed. Without any cache the whole notebook needs more than Kaggle's 12 h limit.")
else:
    print("All patch-feature caches present: the full notebook should take about 1.5-2 h.")
