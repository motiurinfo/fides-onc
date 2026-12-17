# 15.5 Summary of the v8 extensions (all numbers are also in results_final/v8_*.csv)
if RUN_V8:
    out = {"minutes_total": (_time.time() - _v8_t0) / 60,
           "foundation_encoder": FM_NAME if FM_OK else None,
           "coxph_pooled_c": float(concordance_index(time_arr, -coxph_oof_risk, event_arr))}
    comp = pd.DataFrame(v8_rows)
    if len(comp):
        cols = ["analysis", "encoder", "model", "ref", "seed", "fold_mean_c", "pooled_c", "diff",
                "p_patient", "p_site", "mean_entropy"]
        print("All real-data comparisons:")
        print(comp[cols].round(4).to_string(index=False))
    if "sim_df" in globals():
        out["positive_control_pass_rate"] = {f"{r.scenario}/{r.model}/vs_{r.ref}": float(r.pass_rate)
                                             for r in sim_sum.itertuples()}
    with open(os.path.join(RESULTS_DIR, "v8_summary.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=1))
