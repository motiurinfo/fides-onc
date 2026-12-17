# 15.2 Architecture comparison on the SwAV features: image-free deep model, mean pooling, gated
#      attention MIL (ABMIL) and the paper's cross-attention model, each over five seeds, with
#      patient-level and site-level paired bootstraps against CoxPH-clinical.
if RUN_V8:
    swav = {"bags": wsi_bags, "mask": wsi_mask, "haswsi": has_wsi}
    v8_cfgs = {("SwAV", "xattn"): [{k: fc[k] for k in DEEP_KEYS} for fc in fold_configs]}
    for enc, arch in (("none", "imagefree"), ("SwAV", "meanpool"), ("SwAV", "abmil")):
        print(f"Nested hyperparameter search: {enc}/{arch}")
        v8_cfgs[(enc, arch)] = v8_nested_select(arch, **({} if enc == "none" else swav))
    with open(os.path.join(RESULTS_DIR, "v8_selected_configs.json"), "w") as fh:
        json.dump({f"{e}/{a}": c for (e, a), c in v8_cfgs.items()}, fh, indent=2)

    # Classical models: pooled LSO predictions against CoxPH-clinical
    print("\nClassical models vs CoxPH-clinical (pooled LSO predictions):")
    xc_oof, xc_fold = v8_xgb_lso()
    xf_oof, xf_fold = v8_xgb_lso(X_wsi_mean)
    v8_record("architectures", "none", "xgb_clin", np.nan, xc_fold,
              v8_paired(time_arr, event_arr, xc_oof, coxph_oof_risk, tss_groups.values), "coxph")
    v8_record("architectures", "SwAV", "xgb_pca", np.nan, xf_fold,
              v8_paired(time_arr, event_arr, xf_oof, coxph_oof_risk, tss_groups.values), "coxph")

    v8_oofs = {}
    for (enc, arch), cfgs in v8_cfgs.items():
        print(f"\n{enc}/{arch}: {len(V8_SEEDS)} seeds")
        b = {} if enc == "none" else swav
        for s in V8_SEEDS:
            o = v8_oof(arch, b.get("bags"), b.get("mask"), b.get("haswsi"), cfgs, s)
            v8_oofs[(enc, arch, s)] = o
            i = o["idx"]
            res = v8_paired(time_arr[i], event_arr[i], o["risk"], coxph_oof_risk[i], tss_groups.values[i])
            ent = v8_entropy(i, o["attn"], wsi_mask, has_wsi) if arch in ("xattn", "abmil") else float("nan")
            v8_record("architectures", enc, arch, s, o["fold_c"], res, "coxph", ent)

    # Reproducibility check: SwAV/xattn must reproduce the paper's multi-seed table exactly
    try:
        _ms = pd.read_csv(os.path.join(RESULTS_DIR, "multiseed_robustness.csv"))
        _new = pd.DataFrame([r for r in v8_rows if r["analysis"] == "architectures"
                             and r["encoder"] == "SwAV" and r["model"] == "xattn"])
        _m = _ms.merge(_new, on="seed")
        print(f"\nReproduction of the multi-seed table (max |C diff| over seeds): "
              f"{np.abs(_m['c_deep'] - _m['pooled_c']).max():.2e}  (0 = identical)")
    except Exception as ex:
        print("Multi-seed reproduction check skipped:", ex)

    _a = pd.DataFrame([r for r in v8_rows if r["analysis"] == "architectures"])
    _summ = (_a.groupby(["encoder", "model"])
               .agg(n=("pooled_c", "size"), pooled_c_mean=("pooled_c", "mean"), pooled_c_min=("pooled_c", "min"),
                    pooled_c_max=("pooled_c", "max"), diff_mean=("diff", "mean"),
                    n_worse=("diff", lambda d: int((d < 0).sum())),
                    n_p_site_lt_05=("p_site", lambda p: int((p < 0.05).sum())),
                    entropy_mean=("mean_entropy", "mean"))
               .reset_index())
    _summ.to_csv(os.path.join(RESULTS_DIR, "v8_architecture_summary.csv"), index=False)
    print("\nSummary over seeds (SwAV features; reference CoxPH-clinical pooled C "
          f"{concordance_index(time_arr, -coxph_oof_risk, event_arr):.3f}):")
    print(_summ.round(4).to_string(index=False))
    print(f"[15.2 done, {(_time.time() - _v8_t0) / 60:.1f} min since 15.0]")
