# The audit for one cohort, with the v8 helpers unchanged. The helpers read module-level names
# (X_clin_raw, X_clin_std, time_arr, event_arr, tss_groups, site_folds, ...); set_cohort assigns them.
def set_cohort(X_raw, t, e, pids, tss):
    global X_clin_raw, X_clin_std, time_arr, event_arr, patient_ids, tss_groups, CLINICAL_DIM
    global std_folds, site_folds
    X_clin_raw = X_raw.reset_index(drop=True)
    time_arr, event_arr = np.asarray(t, dtype=float), np.asarray(e, dtype=float)
    patient_ids, tss_groups = pd.Series(pids).reset_index(drop=True), pd.Series(tss).reset_index(drop=True)
    CLINICAL_DIM = X_clin_raw.shape[1]
    X_clin_std = (X_clin_raw - X_clin_raw.mean()) / (X_clin_raw.std().replace(0, 1.0))
    X_clin_std = X_clin_std.fillna(0.0)
    std_folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(X_clin_raw, event_arr))
    site_folds = list(GroupKFold(n_splits=5).split(X_clin_raw, event_arr, groups=tss_groups))

def cohort_description(name, bags, mask, has):
    n_p = mask.sum(1) * (has == 1)
    d = {"cohort": name, "n": int(len(time_arr)), "events": int(event_arr.sum()),
         "event_rate": float(event_arr.mean()), "sites": int(tss_groups.nunique()),
         "clinical_features": int(CLINICAL_DIM), "feature_names": list(X_clin_raw.columns),
         "median_followup_days": float(np.median(time_arr)),
         "usable_wsi_rate": float(has.mean()),
         "patches_per_patient_mean": float(n_p[has == 1].mean()) if has.sum() else 0.0,
         "patches_per_patient_median": float(np.median(n_p[has == 1])) if has.sum() else 0.0,
         "patches_per_patient_min": int(n_p[has == 1].min()) if has.sum() else 0,
         "site_fold_test_n": [int(len(te)) for _, te in site_folds],
         "site_fold_test_events": [int(event_arr[te].sum()) for _, te in site_folds]}
    print(json.dumps({k: v for k, v in d.items() if k != "feature_names"}, indent=1))
    return d

def run_audit(name, bags, mask, has, enc_name=FM_NAME, archs=("imagefree", "meanpool", "abmil", "xattn")):
    """Standard CV vs Leave-Sites-Out for the classical models, then every model against CoxPH-clinical
    under LSO with patient- and site-level paired bootstrap; deep models with nested selection, 5 seeds."""
    global X_wsi_mean, v8_rows, V8_CSV, V8_BOOT
    done_csv = os.path.join(RESULTS_DIR, f"v9_{name}_summary.csv")
    if os.path.exists(done_csv):
        print(f"[{name}] audit already finished in an earlier run; loading {done_csv}")
        return pd.read_csv(done_csv), json.load(open(os.path.join(RESULTS_DIR, f"v9_{name}_cohort.json")))
    t_a = time.time()
    V8_BOOT = N_BOOT
    V8_CSV = os.path.join(RESULTS_DIR, f"v9_{name}_model_comparison.csv")
    v8_rows = []
    desc = cohort_description(name, bags, mask, has)
    json.dump(desc, open(os.path.join(RESULTS_DIR, f"v9_{name}_cohort.json"), "w"), indent=2)

    # 1. Classical models under both schemes (fold means, as in Table 1 of the paper)
    X_wsi_mean = mean_pooled_df(bags.astype(np.float32), mask, has)
    y_xgb = np.where(event_arr == 1, time_arr, -time_arr)
    rows = []
    for scheme, folds in (("standard-CV", std_folds), ("leave-sites-out", site_folds)):
        res = run_classical_baselines(folds, y_xgb, scheme)
        for m, vals in res.items():
            mu, lo, hi = bootstrap_ci(vals)
            rows.append({"model": m, "scheme": scheme, "mean_c_index": mu, "ci_low": lo, "ci_high": hi,
                         "fold_c": json.dumps([float(v) for v in vals])})
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS_DIR, f"v9_{name}_classical_std_vs_lso.csv"), index=False)

    # 2. Pooled out-of-fold LSO predictions and paired tests against CoxPH-clinical
    cox_oof, cox_fold = v8_cox_lso()
    xc_oof, xc_fold = v8_xgb_lso()
    xf_oof, xf_fold = v8_xgb_lso(X_wsi_mean)
    g = tss_groups.values
    print(f"[{name}] CoxPH-clinical LSO: pooled C={concordance_index(time_arr, -cox_oof, event_arr):.3f}, "
          f"fold mean={np.mean(cox_fold):.3f}")
    v8_record("classical", "none", "xgb_clin", np.nan, xc_fold, v8_paired(time_arr, event_arr, xc_oof, cox_oof, g), "coxph")
    v8_record("classical", enc_name, "xgb_pca", np.nan, xf_fold, v8_paired(time_arr, event_arr, xf_oof, cox_oof, g), "coxph")
    v8_record("classical", enc_name, "xgb_pca", np.nan, xf_fold, v8_paired(time_arr, event_arr, xf_oof, xc_oof, g), "xgb_clin")

    # 3. Deep models: nested site-grouped hyperparameter search, then 5 seeds
    cfgs_all = {}
    for arch in archs:
        if hours_used() > 11.3:
            print(f"Time limit: skipping {arch} and later architectures."); break
        b = None if arch == "imagefree" else (bags, mask, has)
        kw = {} if b is None else {"bags": bags, "mask": mask, "haswsi": has}
        print(f"\n[{name}] nested search: {arch}")
        cfgs = v8_nested_select(arch, **kw)
        cfgs_all[arch] = cfgs
        for s in SEEDS:
            o = v8_oof(arch, *(b if b else (None, None, None)), cfgs, s)
            i = o["idx"]
            res = v8_paired(time_arr[i], event_arr[i], o["risk"], cox_oof[i], g[i])
            ent = v8_entropy(i, o["attn"], mask, has) if arch in ("abmil", "xattn") else float("nan")
            v8_record("deep", "none" if b is None else enc_name, arch, s, o["fold_c"], res, "coxph", ent)
    json.dump({a: c for a, c in cfgs_all.items()}, open(os.path.join(RESULTS_DIR, f"v9_{name}_selected_configs.json"), "w"), indent=2)

    df = pd.DataFrame(v8_rows)
    summ = (df[df.ref == "coxph"].groupby(["encoder", "model"])
            .agg(n=("pooled_c", "size"), pooled_c_mean=("pooled_c", "mean"), pooled_c_min=("pooled_c", "min"),
                 pooled_c_max=("pooled_c", "max"), coxph_pooled_c=("ref_pooled_c", "mean"),
                 fold_mean_c=("fold_mean_c", "mean"), diff_mean=("diff", "mean"),
                 n_better=("diff", lambda d: int((d > 0).sum())),
                 n_sig_better_site=("p_site", lambda p: int(((p < 0.05) & (df.loc[p.index, "diff"] > 0)).sum())),
                 n_sig_worse_site=("p_site", lambda p: int(((p < 0.05) & (df.loc[p.index, "diff"] < 0)).sum())),
                 entropy_mean=("mean_entropy", "mean"))
            .reset_index().sort_values("pooled_c_mean", ascending=False))
    summ.insert(0, "cohort", name)
    summ.to_csv(os.path.join(RESULTS_DIR, f"v9_{name}_summary.csv"), index=False)
    print(f"\n[{name}] summary against CoxPH-clinical (pooled C {concordance_index(time_arr, -cox_oof, event_arr):.3f}):")
    print(summ.round(4).to_string(index=False))
    print(f"[{name}] audit took {(time.time() - t_a) / 60:.1f} min")
    return summ, desc
