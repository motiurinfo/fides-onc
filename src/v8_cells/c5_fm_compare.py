# 15.3b Same comparisons with the foundation-model features
if RUN_V8 and FM_OK:
    fm = {"bags": fm_bags, "mask": fm_mask, "haswsi": fm_has}
    X_wsi_fm = mean_pooled_df(fm_bags, fm_mask, fm_has)

    print(f"Classical fusion with {FM_NAME} features (XGB + 32 PCA components):")
    xf_fm_oof, xf_fm_fold = v8_xgb_lso(X_wsi_fm)
    v8_record("foundation_encoder", FM_NAME, "xgb_pca", np.nan, xf_fm_fold,
              v8_paired(time_arr, event_arr, xf_fm_oof, coxph_oof_risk, tss_groups.values), "coxph")
    v8_record("foundation_encoder", FM_NAME, "xgb_pca", np.nan, xf_fm_fold,
              v8_paired(time_arr, event_arr, xf_fm_oof, xc_oof, tss_groups.values), "xgb_clin")

    for arch in ("meanpool", "abmil", "xattn"):
        print(f"\nNested hyperparameter search: {FM_NAME}/{arch}")
        v8_cfgs[(FM_NAME, arch)] = v8_nested_select(arch, **fm)
        for s in V8_SEEDS:
            o = v8_oof(arch, fm_bags, fm_mask, fm_has, v8_cfgs[(FM_NAME, arch)], s)
            v8_oofs[(FM_NAME, arch, s)] = o
            i = o["idx"]
            res = v8_paired(time_arr[i], event_arr[i], o["risk"], coxph_oof_risk[i], tss_groups.values[i])
            ent = v8_entropy(i, o["attn"], fm_mask, fm_has) if arch != "meanpool" else float("nan")
            v8_record("foundation_encoder", FM_NAME, arch, s, o["fold_c"], res, "coxph", ent)
    with open(os.path.join(RESULTS_DIR, "v8_selected_configs.json"), "w") as fh:
        json.dump({f"{e}/{a}": c for (e, a), c in v8_cfgs.items()}, fh, indent=2)

    _f = pd.DataFrame([r for r in v8_rows if r["analysis"] == "foundation_encoder" and r["ref"] == "coxph"])
    _fs = (_f.groupby("model")
             .agg(n=("pooled_c", "size"), pooled_c_mean=("pooled_c", "mean"), pooled_c_min=("pooled_c", "min"),
                  pooled_c_max=("pooled_c", "max"), fold_mean_c=("fold_mean_c", "mean"), diff_mean=("diff", "mean"),
                  n_better=("diff", lambda d: int((d > 0).sum())),
                  n_p_site_lt_05=("p_site", lambda p: int((p < 0.05).sum())),
                  entropy_mean=("mean_entropy", "mean"))
             .reset_index())
    _fs.insert(0, "encoder", FM_NAME)
    _fs.to_csv(os.path.join(RESULTS_DIR, "v8_foundation_encoder_summary.csv"), index=False)
    print(f"\nSummary over seeds ({FM_NAME} features, reference CoxPH-clinical):")
    print(_fs.round(4).to_string(index=False))
    print(f"[15.3 done, {(_time.time() - _v8_t0) / 60:.1f} min since 15.0]")
elif RUN_V8:
    print("Skipped: no foundation encoder available.")
