# 15.4 Semi-synthetic positive control: does the audit PASS fusion when the images carry signal?
# Real patients, real clinical data and real SwAV patch features; only the outcome is simulated, from
#   log-hazard = clinical linear predictor + gamma * image score,
# with Weibull event times and exponential censoring tuned to a target event rate.
#   global image score: projection of the mean-pooled slide embedding on a slide-level principal axis
#   local image score : the highest projection of any single patch on a patch-level principal axis
#                       (signal sits in one patch, so attention could in principle find it)
# gamma = 0 is a negative control. The event rate is set to the real cohort (14%) or to 50%.
if RUN_V8:
    N_ = len(X_clin_raw)
    valid = has_wsi == 1.0
    _d = X_clin_raw.copy(); _d["time"], _d["event"] = time_arr, event_arr
    _cph_all = CoxPHFitter(penalizer=0.1).fit(_d, duration_col="time", event_col="event")
    lp_clin = np.log(_cph_all.predict_partial_hazard(X_clin_raw).values.astype(float))
    lp_clin = lp_clin - lp_clin.mean()

    SIM_PC = 1          # second principal axis; its association with site is reported in sim_info
    pca_g = PCA(n_components=SIM_PC + 1, random_state=SEED).fit(wsi_mean_pooled[valid])
    z_glob = np.zeros(N_); z_glob[valid] = pca_g.transform(wsi_mean_pooled[valid])[:, SIM_PC]
    _rs = np.random.default_rng(SEED)
    _pool = wsi_bags[valid][wsi_mask[valid]]
    _sub = _pool[_rs.choice(len(_pool), size=min(len(_pool), 20000), replace=False)]
    pca_l = PCA(n_components=SIM_PC + 1, random_state=SEED).fit(_sub)
    _u = pca_l.components_[SIM_PC]
    _proj = np.einsum("npd,d->np", wsi_bags, _u) - float(pca_l.mean_ @ _u)
    z_loc = np.zeros(N_)
    z_loc[valid] = np.where(wsi_mask[valid], _proj[valid], -np.inf).max(axis=1)
    _zmean_loc = np.zeros(N_)
    _zmean_loc[valid] = (np.where(wsi_mask[valid], _proj[valid], 0).sum(1) / wsi_mask[valid].sum(1))
    del _pool, _sub, _proj

    def _standardise(z):
        z = z.copy(); z[valid] = (z[valid] - z[valid].mean()) / z[valid].std(); z[~valid] = 0.0
        return z
    z_glob, z_loc = _standardise(z_glob), _standardise(z_loc)

    def _site_r2(z):
        s = pd.Series(z[valid]); g = tss_groups.values[valid]
        return float(s.groupby(g).transform("mean").var() / s.var())
    sim_info = {"sd_clinical_lp": float(lp_clin.std()),
                "corr_global_vs_clinical_lp": float(np.corrcoef(z_glob[valid], lp_clin[valid])[0, 1]),
                "corr_local_vs_clinical_lp": float(np.corrcoef(z_loc[valid], lp_clin[valid])[0, 1]),
                "corr_local_max_vs_patch_mean": float(np.corrcoef(z_loc[valid], _zmean_loc[valid])[0, 1]),
                "site_r2_global": _site_r2(z_glob), "site_r2_local": _site_r2(z_loc)}
    print("Simulation design:", json.dumps(sim_info, indent=1))

    def simulate_outcome(eta, target_event_rate, rep, k=1.2, median0=3000.0):
        rng = np.random.default_rng(10_000 + rep)
        lam = np.log(2) / median0 ** k
        T = (-np.log(rng.uniform(size=len(eta))) / (lam * np.exp(eta))) ** (1.0 / k)
        E = rng.exponential(size=len(eta))           # censoring time = E / rate
        lo, hi = 1e-9, 10.0
        for _ in range(100):                         # event share falls as the censoring rate rises
            mid = np.sqrt(lo * hi)
            lo, hi = (mid, hi) if np.mean(T <= E / mid) > target_event_rate else (lo, mid)
        C = E / np.sqrt(lo * hi)
        t = np.maximum(np.minimum(T, C), 1.0)
        return t, (T <= C).astype(float)

    SIM_GAMMA = 0.7      # log hazard ratio per SD of the image score
    SIM_SCENARIOS = [("null", None, 0.0, 0.14),
                     ("global", "global", SIM_GAMMA, 0.14), ("global_50ev", "global", SIM_GAMMA, 0.50),
                     ("local", "local", SIM_GAMMA, 0.14), ("local_50ev", "local", SIM_GAMMA, 0.50)]
    cfg_x = v8_cfgs[("SwAV", "xattn")]
    cfg_a = v8_cfgs.get(("SwAV", "abmil"), cfg_x)
    groups_all = tss_groups.values
    sim_rows = []
    for name, kind, gamma, er in SIM_SCENARIOS:
        z = {"global": z_glob, "local": z_loc}.get(kind, np.zeros(N_))
        eta = lp_clin + gamma * z
        for rep in range(V8_SIM_REPS):
            t_s, e_s = simulate_outcome(eta, er, rep)
            oracle_full = concordance_index(t_s, -eta, e_s)
            oracle_clin = concordance_index(t_s, -lp_clin, e_s)
            cox_s, cox_f = v8_cox_lso(t_s, e_s)
            xc_s, xc_f = v8_xgb_lso(None, t_s, e_s)
            xf_s, xf_f = v8_xgb_lso(X_wsi_mean, t_s, e_s)
            dx = v8_oof("xattn", wsi_bags, wsi_mask, has_wsi, cfg_x, SEED, t=t_s, e=e_s)
            da = v8_oof("abmil", wsi_bags, wsi_mask, has_wsi, cfg_a, SEED, t=t_s, e=e_s)
            comps = [("xgb_pca", xf_s, xf_f, cox_s, "coxph", np.nan),
                     ("xgb_pca", xf_s, xf_f, xc_s, "xgb_clin", np.nan)]
            for lab, o in (("xattn", dx), ("abmil", da)):
                full = np.full(N_, np.nan); full[o["idx"]] = o["risk"]
                comps.append((lab, full, o["fold_c"], cox_s, "coxph",
                              v8_entropy(o["idx"], o["attn"], wsi_mask, has_wsi)))
            base = {"scenario": name, "signal": kind or "none", "gamma": gamma, "target_event_rate": er,
                    "rep": rep, "event_rate": float(e_s.mean()), "n_events": int(e_s.sum()),
                    "oracle_c_full": float(oracle_full), "oracle_c_clinical": float(oracle_clin),
                    "coxph_fold_mean_c": float(np.mean(cox_f)), "xgb_clin_fold_mean_c": float(np.mean(xc_f))}
            for lab, risk, fc, ref, refname, ent in comps:
                res = v8_paired(t_s, e_s, risk, ref, groups_all, n_boot=V8_SIM_BOOT)
                sim_rows.append({**base, "model": lab, "ref": refname, "fold_mean_c": float(np.mean(fc)),
                                 **res, "mean_entropy": ent,
                                 "audit_pass": bool(res["diff"] > 0 and res["p_site"] < 0.05)})
            pd.DataFrame(sim_rows).to_csv(os.path.join(RESULTS_DIR, "v8_positive_control.csv"), index=False)
            print(f"[{name} rep {rep}] events={int(e_s.sum())} ({e_s.mean():.0%})  oracle C: full={oracle_full:.3f} "
                  f"clinical-only={oracle_clin:.3f}")
            for r in sim_rows[-len(comps):]:
                print(f"    {r['model']:<8} vs {r['ref']:<8} diff={r['diff']:+.3f}  p(site)={r['p_site']:.3f}  "
                      f"pass={r['audit_pass']}" + ("" if np.isnan(r["mean_entropy"]) else f"  H={r['mean_entropy']:.4f}"))

    sim_df = pd.DataFrame(sim_rows)
    sim_sum = (sim_df.groupby(["scenario", "model", "ref"], sort=False)
                 .agg(reps=("rep", "size"), events=("n_events", "mean"), diff_mean=("diff", "mean"),
                      pass_rate=("audit_pass", "mean"), p_site_median=("p_site", "median"),
                      entropy_mean=("mean_entropy", "mean"), oracle_gain=("oracle_c_full", "mean"))
                 .reset_index())
    sim_sum["oracle_gain"] = sim_sum["oracle_gain"] - sim_df.groupby(["scenario", "model", "ref"], sort=False)[
        "oracle_c_clinical"].mean().values
    sim_sum.to_csv(os.path.join(RESULTS_DIR, "v8_positive_control_summary.csv"), index=False)
    with open(os.path.join(RESULTS_DIR, "v8_positive_control_design.json"), "w") as fh:
        json.dump({**sim_info, "gamma": SIM_GAMMA, "sim_pc": SIM_PC, "weibull_shape": 1.2,
                   "scenarios": SIM_SCENARIOS, "reps": V8_SIM_REPS, "n_boot": V8_SIM_BOOT}, fh, indent=2)
    print("\nPositive-control summary (audit_pass = fusion better than reference with site-level p<0.05):")
    print(sim_sum.round(4).to_string(index=False))
    print(f"[15.4 done, {(_time.time() - _v8_t0) / 60:.1f} min since 15.0]")
