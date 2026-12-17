# 15.1 Fold-internal preprocessing, and extra clinical-only baselines (RSF)
# (a) The main pipeline imputes medians and z-scores with whole-cohort statistics. Here both are
#     fitted on the training patients of each LSO fold only, and the main models are re-run.
def preprocess_clinical_nofill(df_raw):
    """Same as preprocess_clinical, but leaves missing values in place."""
    df = df_raw.copy()
    vs = df["vital_status"]
    if vs.dtype == object:
        df["event"] = vs.apply(lambda x: 1 if str(x).lower() == "dead" else 0)
    else:
        uniq = sorted(vs.dropna().unique().tolist())
        if uniq == [0, 1]:
            df["event"] = vs.astype(float)
        else:
            counts = vs.value_counts()
            df["event"] = (vs == counts.idxmin()).astype(float)
    df["time"] = df["Time"]
    df = df.dropna(subset=["time", "event"])
    df = df[df["time"] > 0].reset_index(drop=True)
    exclude_cols = ["bcr_patient_barcode", "vital_status", "Time", "time", "event"]
    X = df.drop(columns=[c for c in exclude_cols if c in df.columns])
    cat_cols = X.select_dtypes(include=["object", "bool"]).columns
    if len(cat_cols) > 0:
        X = pd.get_dummies(X, columns=cat_cols, drop_first=True)
    X.columns = [re.sub(r"[^0-9a-zA-Z_]", "_", str(c)) for c in X.columns]
    if X.columns.duplicated().any():
        X.columns = [f"{c}__{i}" if dup else c
                     for i, (c, dup) in enumerate(zip(X.columns, X.columns.duplicated()))]
    return X.reset_index(drop=True), df["bcr_patient_barcode"].reset_index(drop=True)

if RUN_V8:
    X_nan, _pid_chk = preprocess_clinical_nofill(df_raw)
    assert list(X_nan.columns) == list(X_clin_raw.columns), "column mismatch with X_clin_raw"
    assert (_pid_chk.values == patient_ids.values).all(), "row order mismatch with X_clin_raw"
    _chk = X_nan.fillna(X_nan.median(numeric_only=True)).astype(float).values
    assert np.allclose(_chk, X_clin_raw.astype(float).values, equal_nan=True), "X_nan + cohort median != X_clin_raw"
    print(f"Missing clinical values: {int(X_nan.isna().sum().sum())} cells in "
          f"{int(X_nan.isna().any(axis=1).sum())} patients")

    fi_oof = {k: np.full(len(X_nan), np.nan) for k in ("coxph", "xgb_clin", "xgb_pca", "deep_xattn")}
    fi_fold = {k: [] for k in fi_oof}
    y_all = np.where(event_arr == 1, time_arr, -time_arr)
    for f, (tr_idx, te_idx) in enumerate(site_folds):
        med = X_nan.iloc[tr_idx].median(numeric_only=True)
        Xf = X_nan.fillna(med)
        Xf = Xf.fillna(0.0)        # a column with no observed value in this training fold
        mu = Xf.iloc[tr_idx].astype(float).mean()
        sd = Xf.iloc[tr_idx].astype(float).std().replace(0, 1.0)
        Xs = ((Xf.astype(float) - mu) / sd).fillna(0.0).values

        d = Xf.iloc[tr_idx].copy(); d["time"], d["event"] = time_arr[tr_idx], event_arr[tr_idx]
        r = CoxPHFitter(penalizer=0.1).fit(d, duration_col="time", event_col="event") \
            .predict_partial_hazard(Xf.iloc[te_idx]).values
        fi_oof["coxph"][te_idx] = r

        rng = np.random.default_rng(SEED + f)
        perm = rng.permutation(len(tr_idx)); n_val = max(1, int(0.15 * len(tr_idx)))
        sub_idx, val_idx = tr_idx[perm[n_val:]], tr_idx[perm[:n_val]]
        _, p = fit_predict_xgb(Xf.iloc[sub_idx], y_all[sub_idx], Xf.iloc[val_idx], y_all[val_idx], Xf.iloc[te_idx])
        fi_oof["xgb_clin"][te_idx] = p
        pca, wmed = fit_wsi_pca(X_wsi_mean.iloc[sub_idx])
        mk = lambda ix: pd.concat([Xf.iloc[ix].reset_index(drop=True),
                                   transform_wsi_pca(X_wsi_mean.iloc[ix], pca, wmed).reset_index(drop=True)], axis=1)
        _, p = fit_predict_xgb(mk(sub_idx), y_all[sub_idx], mk(val_idx), y_all[val_idx], mk(te_idx))
        fi_oof["xgb_pca"][te_idx] = p

        cfg = {k: fold_configs[f][k] for k in DEEP_KEYS}     # hyperparameters from the main nested CV
        set_global_seed(SEED)
        m, _ = v8_train("xattn", wsi_bags.shape[2],
                        v8_tensors(sub_idx, wsi_bags, wsi_mask, has_wsi, clin=Xs),
                        v8_tensors(val_idx, wsi_bags, wsi_mask, has_wsi, clin=Xs), cfg, max_epochs=200, patience=20)
        m.eval()
        with torch.no_grad():
            tt = v8_tensors(te_idx, wsi_bags, wsi_mask, has_wsi, clin=Xs)
            r, _ = m(tt["clin"], tt["patches"], tt["mask"], tt["has_wsi"])
        fi_oof["deep_xattn"][te_idx] = r.cpu().numpy()
        for k in fi_oof:
            fi_fold[k].append(concordance_index(time_arr[te_idx], -fi_oof[k][te_idx], event_arr[te_idx]))
        print(f"fold {f}: " + "  ".join(f"{k}={fi_fold[k][-1]:.3f}" for k in fi_oof))

    v7_fold_means = {"coxph": np.mean(classical_site["coxph_clinical"]),
                     "xgb_clin": np.mean(classical_site["xgb_clinical"]),
                     "xgb_pca": np.mean(classical_site["xgb_fusion_pca"]),
                     "deep_xattn": deep_outer_df["c_index"].mean()}
    fi_rows = []
    for k in fi_oof:
        fi_rows.append({"model": k, "fold_mean_c_fold_internal": float(np.mean(fi_fold[k])),
                        "fold_mean_c_whole_cohort": float(v7_fold_means[k]),
                        "pooled_c_fold_internal": float(concordance_index(time_arr, -fi_oof[k], event_arr)),
                        **{f"fold{i}": float(c) for i, c in enumerate(fi_fold[k])}})
    fi_df = pd.DataFrame(fi_rows)
    fi_df.to_csv(os.path.join(RESULTS_DIR, "v8_fold_internal_preprocessing.csv"), index=False)
    print("\nFold-internal vs whole-cohort preprocessing (fold-mean C-index, LSO):")
    print(fi_df[["model", "fold_mean_c_whole_cohort", "fold_mean_c_fold_internal", "pooled_c_fold_internal"]]
          .round(3).to_string(index=False))
    print("\nPaired tests with fold-internal preprocessing (reference: CoxPH-clinical, same preprocessing):")
    for k in ("xgb_clin", "xgb_pca", "deep_xattn"):
        v8_record("fold_internal_preproc", "SwAV" if k != "xgb_clin" else "none", k, SEED,
                  fi_fold[k], v8_paired(time_arr, event_arr, fi_oof[k], fi_oof["coxph"], tss_groups.values),
                  "coxph_fold_internal")

    # (b) Random survival forest, clinical features only, LSO (a non-linear clinical baseline).
    # Optional: some scikit-survival builds cannot import their forest module with scikit-learn 1.8
    # (missing sklearn.ensemble._bootstrap). Then the RSF is skipped and the run continues.
    try:
        from sksurv.ensemble import RandomSurvivalForest
        _HAS_RSF = _HAS_SKSURV
    except Exception as ex:
        _HAS_RSF = False
        print(f"RSF skipped: scikit-survival forest could not be imported ({type(ex).__name__}: {ex}).")
    if _HAS_RSF:
        rsf_oof, rsf_fold = np.full(len(X_clin_raw), np.nan), []
        Xc = X_clin_raw.astype(float).values
        for tr_idx, te_idx in site_folds:
            rsf = RandomSurvivalForest(n_estimators=300, min_samples_leaf=15, max_features="sqrt",
                                       n_jobs=-1, random_state=SEED)
            rsf.fit(Xc[tr_idx], Surv.from_arrays(event_arr[tr_idx].astype(bool), time_arr[tr_idx]))
            rsf_oof[te_idx] = rsf.predict(Xc[te_idx])
            rsf_fold.append(concordance_index(time_arr[te_idx], -rsf_oof[te_idx], event_arr[te_idx]))
        print("\nRandom survival forest (clinical only) vs CoxPH-clinical:")
        v8_record("clinical_baselines", "none", "rsf", np.nan, rsf_fold,
                  v8_paired(time_arr, event_arr, rsf_oof, coxph_oof_risk, tss_groups.values), "coxph")
    elif not _HAS_SKSURV:
        print("scikit-survival not available: RSF skipped.")
    print(f"[15.1 done, {(_time.time() - _v8_t0) / 60:.1f} min since 15.0]")
