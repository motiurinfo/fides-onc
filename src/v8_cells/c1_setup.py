# 15.0 Setup for the v8 extensions: shared models, training loop and paired tests
import time as _time
_v8_t0 = _time.time()

RUN_V8 = True
V8_SEEDS = [42, 1, 7, 13, 99]
# Foundation encoder for Section 15.3. "phikon_v2" and "phikon" download without approval.
# "uni" and "h_optimus_0" need an approved Hugging Face account: add a Kaggle secret named
# HF_TOKEN (Add-ons -> Secrets). If the chosen encoder fails to load, phikon_v2 then phikon are tried.
V8_FM = "phikon_v2"
V8_SIM_REPS = 3       # replicates per positive-control scenario
V8_BOOT = 2000        # bootstrap resamples, real-data tests
V8_SIM_BOOT = 1000    # bootstrap resamples inside the simulation
V8_CSV = os.path.join(RESULTS_DIR, "v8_model_comparison.csv")
DEEP_KEYS = ("embed_dim", "dropout", "weight_decay", "n_heads")


class GatedABMIL(nn.Module):
    """Gated attention MIL pooling (Ilse et al., 2018)."""
    def __init__(self, patch_dim, embed_dim, dropout=0.2):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(patch_dim, embed_dim), nn.ReLU(), nn.Dropout(dropout))
        self.V = nn.Linear(embed_dim, embed_dim)
        self.U = nn.Linear(embed_dim, embed_dim)
        self.w = nn.Linear(embed_dim, 1)
        self.no_wsi_fallback = nn.Parameter(torch.zeros(embed_dim))

    def forward(self, patches, mask, has_wsi):
        h = self.proj(patches)
        a = self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))).squeeze(-1)
        a = torch.softmax(a.masked_fill(~mask, float("-inf")), dim=1)
        z = (a.unsqueeze(-1) * h).sum(dim=1)
        g = has_wsi.unsqueeze(1)
        fb = self.no_wsi_fallback.unsqueeze(0).expand(z.size(0), -1)
        return g * z + (1 - g) * fb, a


class MeanPoolMIL(nn.Module):
    """Plain average of projected patch embeddings (no attention)."""
    def __init__(self, patch_dim, embed_dim, dropout=0.2):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(patch_dim, embed_dim), nn.ReLU(), nn.Dropout(dropout))
        self.no_wsi_fallback = nn.Parameter(torch.zeros(embed_dim))

    def forward(self, patches, mask, has_wsi):
        h = self.proj(patches)
        m = mask.float().unsqueeze(-1)
        z = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        g = has_wsi.unsqueeze(1)
        fb = self.no_wsi_fallback.unsqueeze(0).expand(z.size(0), -1)
        return g * z + (1 - g) * fb, None


class V8Net(nn.Module):
    """arch: 'xattn' (the paper's model), 'abmil', 'meanpool' or 'imagefree' (clinical MLP only,
    i.e. a DeepSurv-style network). With arch='xattn' and 2048-d patches the modules are built in the
    same order as FidesOncDeepNet, so a fixed seed gives the same weights as the main model."""
    def __init__(self, arch, clinical_dim, patch_dim, embed_dim=64, n_heads=2, dropout=0.3):
        super().__init__()
        self.arch = arch
        self.clinical_encoder = ClinicalEncoder(clinical_dim, embed_dim, dropout)
        if arch == "xattn":
            self.mil = CrossAttentionMIL(patch_dim, embed_dim, n_heads, dropout)
        elif arch == "abmil":
            self.mil = GatedABMIL(patch_dim, embed_dim, dropout)
        elif arch == "meanpool":
            self.mil = MeanPoolMIL(patch_dim, embed_dim, dropout)
        elif arch == "imagefree":
            self.mil = None
        else:
            raise ValueError(arch)
        in_dim = embed_dim if self.mil is None else 2 * embed_dim
        self.head = nn.Sequential(nn.Linear(in_dim, 32), nn.ReLU(), nn.Dropout(dropout), nn.Linear(32, 1))

    def forward(self, clinical, patches, mask, has_wsi):
        c = self.clinical_encoder(clinical)
        if self.mil is None:
            return self.head(c).squeeze(-1), None
        if self.arch == "xattn":
            w, a = self.mil(patches, mask, c, has_wsi)
        else:
            w, a = self.mil(patches, mask, has_wsi)
        return self.head(torch.cat([c, w], dim=1)).squeeze(-1), a


def v8_tensors(idx, bags=None, mask=None, haswsi=None, clin=None, t=None, e=None):
    clin = X_clin_std.values if clin is None else clin
    t = time_arr if t is None else t
    e = event_arr if e is None else e
    n = len(idx)
    d = {"clin": torch.tensor(np.asarray(clin[idx], dtype=np.float32), device=DEVICE),
         "time": torch.tensor(t[idx], dtype=torch.float32, device=DEVICE),
         "event": torch.tensor(e[idx], dtype=torch.float32, device=DEVICE)}
    if bags is None:   # image-free model: a dummy one-patch bag that the model ignores
        d["patches"] = torch.zeros((n, 1, 1), dtype=torch.float32, device=DEVICE)
        d["mask"] = torch.ones((n, 1), dtype=torch.bool, device=DEVICE)
        d["has_wsi"] = torch.zeros(n, dtype=torch.float32, device=DEVICE)
    else:
        d["patches"] = torch.tensor(bags[idx], dtype=torch.float32, device=DEVICE)
        d["mask"] = torch.tensor(mask[idx], dtype=torch.bool, device=DEVICE)
        d["has_wsi"] = torch.tensor(haswsi[idx], dtype=torch.float32, device=DEVICE)
    return d


def v8_train(arch, patch_dim, train_t, val_t, cfg, max_epochs=150, patience=15, lr=1e-3):
    """Same loop as train_model (full batch, Adam, early stopping on validation C-index)."""
    model = V8Net(arch, train_t["clin"].shape[1], patch_dim, embed_dim=cfg["embed_dim"],
                  n_heads=cfg["n_heads"], dropout=cfg["dropout"]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=cfg["weight_decay"])
    best_val_c, best_state, bad_epochs = -np.inf, None, 0
    for epoch in range(max_epochs):
        model.train(); opt.zero_grad()
        risk, _ = model(train_t["clin"], train_t["patches"], train_t["mask"], train_t["has_wsi"])
        loss = cox_ph_loss(risk, train_t["time"], train_t["event"])
        loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            val_risk, _ = model(val_t["clin"], val_t["patches"], val_t["mask"], val_t["has_wsi"])
            val_c = concordance_index(val_t["time"].cpu().numpy(), -val_risk.cpu().numpy(),
                                      val_t["event"].cpu().numpy())
        if val_c > best_val_c:
            best_val_c, best_state, bad_epochs = val_c, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    model.load_state_dict(best_state)
    return model, best_val_c


def _pdim(bags):
    return 1 if bags is None else bags.shape[2]


def v8_nested_select(arch, bags=None, mask=None, haswsi=None, clin=None):
    """Per-outer-fold hyperparameter choice with the same grid and inner site-grouped 3-fold
    search as the main deep model (Section 7)."""
    cfgs = []
    for outer_fold, (tr_idx, te_idx) in enumerate(site_folds):
        tr_groups = tss_groups.iloc[tr_idx].values
        scores = {tuple(sorted(c.items())): [] for c in GRID}
        for a, b in GroupKFold(n_splits=3).split(tr_idx, event_arr[tr_idx], groups=tr_groups):
            tr_t = v8_tensors(tr_idx[a], bags, mask, haswsi, clin)
            va_t = v8_tensors(tr_idx[b], bags, mask, haswsi, clin)
            for c in GRID:
                set_global_seed(SEED)
                _, vc = v8_train(arch, _pdim(bags), tr_t, va_t, c, max_epochs=100, patience=12)
                scores[tuple(sorted(c.items()))].append(vc)
            del tr_t, va_t
        mean_scores = {k: np.mean(v) for k, v in scores.items()}
        best = dict(max(mean_scores, key=mean_scores.get))
        cfgs.append({k: best[k] for k in DEEP_KEYS})
        print(f"    [{arch}] fold {outer_fold}: chosen {cfgs[-1]} (inner C={mean_scores[max(mean_scores, key=mean_scores.get)]:.3f})")
    return cfgs


def v8_oof(arch, bags, mask, haswsi, cfgs, seed, clin=None, t=None, e=None):
    """Pooled Leave-Sites-Out out-of-fold predictions for one seed (same split and training
    settings as the main model and the multi-seed runs)."""
    t = time_arr if t is None else t
    e = event_arr if e is None else e
    idxs, risks, attns, fold_c = [], [], [], []
    for f, (tr_idx, te_idx) in enumerate(site_folds):
        rng = np.random.default_rng(seed + f)
        perm = rng.permutation(len(tr_idx)); n_val = max(1, int(0.15 * len(tr_idx)))
        ftr, fval = tr_idx[perm[n_val:]], tr_idx[perm[:n_val]]
        set_global_seed(seed)
        m, _ = v8_train(arch, _pdim(bags), v8_tensors(ftr, bags, mask, haswsi, clin, t, e),
                        v8_tensors(fval, bags, mask, haswsi, clin, t, e), cfgs[f], max_epochs=200, patience=20)
        m.eval()
        with torch.no_grad():
            tt = v8_tensors(te_idx, bags, mask, haswsi, clin, t, e)
            r, a = m(tt["clin"], tt["patches"], tt["mask"], tt["has_wsi"])
        r = r.cpu().numpy()
        fold_c.append(concordance_index(t[te_idx], -r, e[te_idx]))
        idxs.append(te_idx); risks.append(r)
        if a is not None:
            attns.append(a.cpu().numpy())
        del m, tt
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"idx": np.concatenate(idxs), "risk": np.concatenate(risks),
            "attn": np.concatenate(attns) if attns else None, "fold_c": fold_c}


def v8_entropy(idx, attn, mask, haswsi):
    if attn is None:
        return float("nan")
    ents = []
    for j, i in enumerate(idx):
        if haswsi[i] == 1.0:
            nv = int(mask[i].sum())
            if nv > 1:
                ents.append(normalized_entropy(attn[j][:mask.shape[1]], nv))
    return float(np.mean(ents)) if ents else float("nan")


def _boot_stats(diffs):
    diffs = np.asarray(diffs, dtype=float)
    diffs = diffs[np.isfinite(diffs)]
    p = 2 * min((diffs > 0).mean(), (diffs < 0).mean())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(lo), float(hi), float(min(p, 1.0))


def _cdiff(t, e, a, b, idx):
    try:
        return concordance_index(t[idx], -a[idx], e[idx]) - concordance_index(t[idx], -b[idx], e[idx])
    except ZeroDivisionError:   # resample without a comparable pair
        return np.nan


def v8_paired(t, e, risk_a, risk_b, groups, n_boot=None, seed=SEED):
    """Observed C-index difference (a minus b) with a patient-level and a site-level paired bootstrap.
    The resampling matches paired_bootstrap_diff and cluster_paired_bootstrap above."""
    n_boot = V8_BOOT if n_boot is None else n_boot
    t, e = np.asarray(t), np.asarray(e)
    risk_a, risk_b, groups = np.asarray(risk_a), np.asarray(risk_b), np.asarray(groups)
    c_a = concordance_index(t, -risk_a, e); c_b = concordance_index(t, -risk_b, e)
    rng = np.random.default_rng(seed)
    n = len(t)
    d_pat = [_cdiff(t, e, risk_a, risk_b, rng.integers(0, n, n)) for _ in range(n_boot)]
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    members = {g: np.where(groups == g)[0] for g in uniq}
    d_site = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        d_site.append(_cdiff(t, e, risk_a, risk_b, np.concatenate([members[g] for g in pick])))
    lo_p, hi_p, p_p = _boot_stats(d_pat)
    lo_s, hi_s, p_s = _boot_stats(d_site)
    return {"pooled_c": float(c_a), "ref_pooled_c": float(c_b), "diff": float(c_a - c_b),
            "ci_patient_lo": lo_p, "ci_patient_hi": hi_p, "p_patient": p_p,
            "ci_site_lo": lo_s, "ci_site_hi": hi_s, "p_site": p_s}


def v8_cox_lso(t=None, e=None, X=None):
    t = time_arr if t is None else t
    e = event_arr if e is None else e
    X = X_clin_raw if X is None else X
    oof, fc = np.full(len(t), np.nan), []
    for tr_idx, te_idx in site_folds:
        d = X.iloc[tr_idx].copy(); d["time"], d["event"] = t[tr_idx], e[tr_idx]
        r = CoxPHFitter(penalizer=0.1).fit(d, duration_col="time", event_col="event") \
            .predict_partial_hazard(X.iloc[te_idx]).values
        oof[te_idx] = r; fc.append(concordance_index(t[te_idx], -r, e[te_idx]))
    return oof, fc


def v8_xgb_lso(X_wsi_df=None, t=None, e=None, X=None):
    """XGB-clinical (X_wsi_df=None) or XGB+PCA fusion under LSO, with the split of Section 5."""
    t = time_arr if t is None else t
    e = event_arr if e is None else e
    X = X_clin_raw if X is None else X
    y = np.where(e == 1, t, -t)
    oof, fc = np.full(len(t), np.nan), []
    for fold, (tr_idx, te_idx) in enumerate(site_folds):
        rng = np.random.default_rng(SEED + fold)
        perm = rng.permutation(len(tr_idx)); n_val = max(1, int(0.15 * len(tr_idx)))
        sub_idx, val_idx = tr_idx[perm[n_val:]], tr_idx[perm[:n_val]]
        if X_wsi_df is None:
            mk = lambda ix: X.iloc[ix]
        else:
            pca, med = fit_wsi_pca(X_wsi_df.iloc[sub_idx])
            mk = lambda ix: pd.concat([X.iloc[ix].reset_index(drop=True),
                                       transform_wsi_pca(X_wsi_df.iloc[ix], pca, med).reset_index(drop=True)], axis=1)
        _, p = fit_predict_xgb(mk(sub_idx), y[sub_idx], mk(val_idx), y[val_idx], mk(te_idx))
        oof[te_idx] = p; fc.append(concordance_index(t[te_idx], -p, e[te_idx]))
    return oof, fc


def mean_pooled_df(bags, mask, haswsi):
    cnt = mask.sum(axis=1, keepdims=True).clip(min=1)
    mp = (bags * mask[:, :, None]).sum(axis=1) / cnt
    mp[haswsi == 0] = np.nan
    return pd.DataFrame(mp, columns=[f"wsi_feat_{i}" for i in range(bags.shape[2])])


v8_rows = []
def v8_record(analysis, encoder, model, seed, fold_c, res, ref, entropy=float("nan")):
    row = {"analysis": analysis, "encoder": encoder, "model": model, "seed": seed,
           "fold_mean_c": float(np.mean(fold_c)), "ref": ref, **res, "mean_entropy": entropy}
    v8_rows.append(row)
    pd.DataFrame(v8_rows).to_csv(V8_CSV, index=False)   # rewritten after every row: partial runs keep results
    print(f"  {encoder:>10} {model:<10} seed={str(seed):>4}  fold-mean C={row['fold_mean_c']:.3f}  "
          f"pooled C={res['pooled_c']:.3f} vs {ref} {res['ref_pooled_c']:.3f}  diff={res['diff']:+.3f}  "
          f"p(patient)={res['p_patient']:.3f}  p(site)={res['p_site']:.3f}"
          + ("" if np.isnan(entropy) else f"  H={entropy:.4f}"))
    return row

print("v8 helpers ready.")
