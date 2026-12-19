# Second cohort: TCGA glioma (GBM + LGG). Survival from the TCGA Pan-Cancer Clinical Data Resource
# (TCGA-CDR; overall survival, OS / OS.time), clinical features recorded at diagnosis only, and one
# diagnostic slide per patient read from the public GDC server.
def load_cdr(path=os.path.join(RESULTS_DIR, "TCGA-CDR-SupplementalTableS1.xlsx")):
    if not os.path.exists(path):
        r = gdc_get(f"{GDC}/data/{CDR_FILE_ID}")
        with open(path + ".tmp", "wb") as f:
            f.write(r.content)
        os.replace(path + ".tmp", path)
    return pd.read_excel(path, sheet_name="TCGA-CDR")

def glioma_clinical(cdr):
    """Features known at diagnosis: age, sex, race (white / black / other or unknown), histological type and
    WHO grade 3 (LGG; GBM is grade 4 by definition and is coded by its histology)."""
    d = cdr[cdr["type"].isin(["GBM", "LGG"])].copy()
    d = d[d["Redaction"].isna()]
    d = d.dropna(subset=["OS", "OS.time"])
    d = d[d["OS.time"] > 0].reset_index(drop=True)
    na = lambda v: isinstance(v, str) and v.startswith("[")
    out = pd.DataFrame({"bcr_patient_barcode": d["bcr_patient_barcode"]})
    out["age"] = pd.to_numeric(d["age_at_initial_pathologic_diagnosis"], errors="coerce")
    out["sex"] = d["gender"].str.lower()
    race = d["race"].where(~d["race"].map(na), "unknown").fillna("unknown").str.lower()
    out["race"] = np.where(race == "white", "white", np.where(race == "black or african american", "black", "other_or_unknown"))
    h = d["histological_type"].astype(str)
    out["histology"] = np.where(h.str.contains("GBM"), "glioblastoma", h.str.lower())
    gr = d["histological_grade"].astype(str)
    out["grade_G3"] = (gr == "G3").astype(float)
    out["time"], out["event"] = d["OS.time"].astype(float).values, d["OS"].astype(float).values
    return out

RUN_GBM_NOW = RUN_GBMLGG and not GBM_DONE
if RUN_GBMLGG and GBM_DONE:
    print("Glioma audit finished in an earlier run; results restored, nothing to do here.")
    print(pd.read_csv(os.path.join(RESULTS_DIR, "v9_gbmlgg_summary.csv")).round(4).to_string(index=False))
if RUN_GBM_NOW:
    _t = time.time()
    try:
        cdr = load_cdr()
        slides = gdc_list_slides(["TCGA-GBM", "TCGA-LGG"])
    except requests.ConnectionError as _ex:
        print(f"!! GLIOMA COHORT NOT RUN: {_ex}\n!! The notebook continues with BRCA. Run it again later for glioma.")
        RUN_GBM_NOW = False
if RUN_GBM_NOW:
    gl = glioma_clinical(cdr)
    # one slide per patient: the first diagnostic slide by name (DX1 where present)
    slides = slides.sort_values("file_name").drop_duplicates("bcr_patient_barcode", keep="first")
    gl = gl.merge(slides[["bcr_patient_barcode", "file_id", "file_name", "file_size"]], on="bcr_patient_barcode", how="inner")
    gl = gl.sort_values("bcr_patient_barcode").reset_index(drop=True)
    gl.drop(columns=["file_id", "file_size"]).to_csv(os.path.join(RESULTS_DIR, "v9_gbmlgg_patients.csv"), index=False)
    X_g = pd.get_dummies(gl[["age", "sex", "race", "histology", "grade_G3"]],
                         columns=["sex", "race", "histology"], drop_first=True).astype(float)
    X_g = X_g.fillna(X_g.median(numeric_only=True))
    X_g.columns = [re.sub(r"[^0-9a-zA-Z_]", "_", c) for c in X_g.columns]
    _rare = [c for c in X_g.columns if c != "age" and min((X_g[c] != 0).sum(), (X_g[c] == 0).sum()) < 20]
    if _rare:   # near-constant indicators make the Cox fit fail in folds where they are all zero
        print("dropping rare indicators:", _rare); X_g = X_g.drop(columns=_rare)
    tss_g = gl["bcr_patient_barcode"].str.split("-").str[1]
    print(f"GBM+LGG: {len(gl)} patients with a diagnostic slide | events {int(gl.event.sum())} "
          f"({gl.event.mean() * 100:.0f}%) | sites {tss_g.nunique()} | features {list(X_g.columns)}")

    _fid, _fsz = gl["file_id"].tolist(), gl["file_size"].tolist()
    def _gbm_load(i):
        return gdc_patient_patches(_fid[i], _fsz[i], GBM_MAX_PATCHES, np.random.default_rng([SEED, i]))
    g_bags, g_mask, g_has, g_log, g_complete = run_extraction(
        f"gbmlgg_{FM_NAME}_p{GBM_MAX_PATCHES}", len(gl), _gbm_load, GBM_MAX_PATCHES,
        workers=GDC_WORKERS, pids=gl["bcr_patient_barcode"].tolist())
    if g_log is not None:
        print(g_log["status"].str.split(":").str[0].value_counts().to_dict())
        if "mb_fetched" in g_log:
            print(f"mean per slide: {g_log['mb_fetched'].mean():.1f} MB, {g_log['sec'].mean():.0f} s")
    print(f"[GBM+LGG extraction step: {(time.time() - _t) / 60:.1f} min, {hours_used():.2f} h used]")

    if g_complete and hours_used() < 11.5 - ANALYSIS_NEED_H:
        set_cohort(X_g, gl["time"].values, gl["event"].values, gl["bcr_patient_barcode"], tss_g)
        gbm_summary, gbm_desc = run_audit("gbmlgg", g_bags, g_mask, g_has)
    else:
        print("GBM+LGG audit skipped in this run (extraction incomplete or not enough time left).")
