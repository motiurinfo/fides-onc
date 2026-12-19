# BRCA with up to BRCA_MAX_PATCHES patches per patient (Phikon-v2). Patch order repeats the v8
# extraction exactly (same RNG stream and shuffle), so the first 32 accepted patches of each patient
# are the patches the paper used; the extra patches come next in the same random order.
if RUN_BRCA_P256:
    _t = time.time()
    _df_raw = pd.read_csv(BRCA_CSV_PATH)
    Xb, tb, eb, pid_b, tss_b = preprocess_clinical(_df_raw)
    print(f"BRCA: N={len(Xb)} | features={Xb.shape[1]} | events={int(eb.sum())} | sites={tss_b.nunique()}")

    # Phase 1: list every patient folder (parallel). Phase 2: shuffle in patient order with the v8 RNG.
    _dirs = _list_patient_dirs(BRCA_WSI_DIR)
    def _ls(pid):
        f = _dirs.get(pid)
        if f is None:
            return None
        return sorted(glob.glob(os.path.join(f, "*.jpg")) + glob.glob(os.path.join(f, "*.jpeg"))
                      + glob.glob(os.path.join(f, "*.png")))
    with cf.ThreadPoolExecutor(BRCA_WORKERS) as _ex:
        _paths = list(_ex.map(_ls, pid_b.tolist()))
    _rng = np.random.default_rng(SEED)            # same stream as extract_wsi_bags / extract_fm_bags
    for _p in _paths:
        if _p:
            _rng.shuffle(_p)
    _avail = np.array([len(p) if p else 0 for p in _paths])
    print(f"patch files per patient: median {np.median(_avail):.0f}, min {_avail.min()}, max {_avail.max()}, "
          f">= {BRCA_MAX_PATCHES}: {(_avail >= BRCA_MAX_PATCHES).mean() * 100:.0f}% of patients")

    def _brca_load(i):
        imgs, rej = [], 0
        for p in (_paths[i] or []):
            if len(imgs) >= BRCA_MAX_PATCHES:
                break
            try:
                arr = np.array(Image.open(p).convert("RGB"))
                if USE_TISSUE_FILTER and tissue_fraction(arr) < MIN_TISSUE_FRACTION:
                    rej += 1; continue
                if USE_STAIN_NORM:
                    arr = macenko_normalize(arr)
                imgs.append(arr)
            except Exception:
                continue
        return imgs, {"files": int(_avail[i]), "rejected": rej}

    b_bags, b_mask, b_has, b_log, b_complete = run_extraction(
        f"brca_{FM_NAME}_p{BRCA_MAX_PATCHES}", len(Xb), _brca_load, BRCA_MAX_PATCHES,
        workers=BRCA_WORKERS, pids=pid_b.tolist())
    print(f"[BRCA extraction step: {(time.time() - _t) / 60:.1f} min, {hours_used():.2f} h used]")

    # Reproducibility check against the v8 32-patch Phikon-v2 cache, if attached
    _v8 = os.path.join(RESULTS_DIR, "wsi_bags_FM-phikon_v2_sn1_tf1_p32.npz")
    if b_complete and os.path.exists(_v8):
        with np.load(_v8) as _z:
            d8 = {k: _z[k] for k in ("bags", "mask", "has_wsi")}
        same_has = bool((d8["has_wsi"] == b_has).all())
        n8 = d8["mask"].sum(1); ok = (b_has == 1) & (d8["has_wsi"] == 1)
        a = b_bags[ok, :32].astype(np.float32); b8 = d8["bags"][ok]
        m8 = d8["mask"][ok]
        cos = (a * b8).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b8, axis=-1) + 1e-8)
        chk = {"same_usable_patients": same_has, "median_cosine_first32_vs_v8": float(np.median(cos[m8])),
               "min_cosine_first32_vs_v8": float(cos[m8].min())}
        json.dump(chk, open(os.path.join(RESULTS_DIR, "v9_brca_check_vs_v8.json"), "w"), indent=2)
        print("Check against v8 32-patch features:", chk)

    if b_complete and hours_used() < 11.5 - ANALYSIS_NEED_H:
        set_cohort(Xb, tb, eb, pid_b, tss_b)
        brca_summary, brca_desc = run_audit(f"brca_p{BRCA_MAX_PATCHES}", b_bags, b_mask, b_has,
                                            archs=("meanpool", "abmil", "xattn"))
    else:
        print("BRCA 256-patch audit skipped in this run (extraction incomplete or not enough time left).")
