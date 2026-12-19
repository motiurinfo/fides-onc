# Draws Fig. 3 of the paper: every configuration against CoxPH-clinical in TCGA-BRCA (a) and TCGA glioma (b),
# and the semi-synthetic positive control (c).
# Usage (from the repository root):
#   python figures/make_fig_results.py results results/v9 figures/fig_results.png
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms as mtrans

res8, res9, out = sys.argv[1], sys.argv[2], sys.argv[3]
mc = pd.read_csv(f"{res8}/v8_model_comparison.csv")
pc = pd.read_csv(f"{res8}/v8_positive_control.csv", keep_default_na=False, na_values=[""])
g9 = pd.read_csv(f"{res9}/v9_gbmlgg_model_comparison.csv")
b9 = pd.read_csv(f"{res9}/v9_brca_p256_model_comparison.csv")
b9 = b9[b9.encoder == "phikon_v2"].assign(encoder="phikon_v2_p256")     # the clinical-only run is the same as in v8
COX_BRCA = 0.7002655796430115
COX_GLIOMA = float(g9[g9.ref == "coxph"].ref_pooled_c.iloc[0])
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
ENC = {"none": "#257de0", "SwAV": "#f47230", "phikon_v2": "#00b894", "phikon_v2_p256": "#00b894"}
HDR = {"none": "No WSI", "SwAV": "SwAV ResNet-50 features", "phikon_v2": "Phikon-v2 features",
       "phikon_v2_p256": "Phikon-v2, 256 patches"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
fig = plt.figure(figsize=(12, 11.4))
gs = fig.add_gridspec(2, 2, height_ratios=[1.3, 1], width_ratios=[1, 1], hspace=0.42, wspace=0.62)
ax, gx, bx = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])


def configs(ax, sel, rows, cox, xlim, title, cox_label):
    pos, y, last = {}, 0.0, None
    for k, (enc, mod, lab) in enumerate(rows):
        if enc != last:
            y -= 0.9 if last is not None else 0.0
            pos[("hdr", enc)] = y; y -= 1.0; last = enc
        pos[k] = y; y -= 1.0
    ys = []
    for k, (enc, mod, lab) in enumerate(rows):
        y = pos[k]; ys.append((y, lab))
        d = sel[(sel.encoder == enc) & (sel.model == mod)]
        rng = np.random.default_rng(k)
        jit = rng.uniform(-0.15, 0.15, len(d)) if len(d) > 1 else np.zeros(len(d))
        sig = (d.p_site < 0.05).values
        ax.scatter(d.pooled_c[sig], y + jit[sig], s=34, color=ENC[enc], edgecolor="white", linewidth=1.2, zorder=3)
        ax.scatter(d.pooled_c[~sig], y + jit[~sig], s=34, facecolor="white", edgecolor=ENC[enc], linewidth=1.6, zorder=3)
        if len(d) > 1:
            m = d.pooled_c.mean()
            ax.plot([m, m], [y - 0.32, y + 0.32], color=INK, lw=2, solid_capstyle="round", zorder=4)
    ax.axvline(cox, color=INK, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(cox - 0.002, 0.55, cox_label, fontsize=8, color=INK, va="bottom", ha="right")
    ax.set_yticks([y for y, _ in ys]); ax.set_yticklabels([l for _, l in ys])
    for t in ax.get_yticklabels():
        t.set_color(INK)
    tr = mtrans.blended_transform_factory(ax.transAxes, ax.transData)
    for enc in dict.fromkeys(e for e, _, _ in rows):
        yh = pos[("hdr", enc)]
        ax.text(-0.02, yh, HDR[enc] + "  ", transform=tr, ha="right", va="center", fontsize=8.5, fontweight="bold", color=INK)
        ax.scatter([-0.015], [yh], s=30, color=ENC[enc], transform=tr, clip_on=False)
    ax.set_xlim(*xlim); ax.set_ylim(min(pos.values()) - 0.7, 1.0)
    ax.set_xlabel("Pooled Leave-Sites-Out C-index (out-of-fold)")
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title(title, loc="left", fontsize=9.5, fontweight="bold", x=-0.62)


rows_brca = [("none", "xgb_clin", "XGB, clinical only"), ("none", "imagefree", "Deep, image-free"),
             ("SwAV", "xgb_pca", "XGB + PCA"), ("SwAV", "meanpool", "Deep, mean pooling"),
             ("SwAV", "abmil", "Deep, gated ABMIL"), ("SwAV", "xattn", "Deep, cross-attention"),
             ("phikon_v2", "xgb_pca", "XGB + PCA"), ("phikon_v2", "meanpool", "Deep, mean pooling"),
             ("phikon_v2", "abmil", "Deep, gated ABMIL"), ("phikon_v2", "xattn", "Deep, cross-attention"),
             ("phikon_v2_p256", "xgb_pca", "XGB + PCA"), ("phikon_v2_p256", "meanpool", "Deep, mean pooling"),
             ("phikon_v2_p256", "abmil", "Deep, gated ABMIL"), ("phikon_v2_p256", "xattn", "Deep, cross-attention")]
sel_brca = pd.concat([mc[mc.analysis.isin(["architectures", "foundation_encoder"])], b9], ignore_index=True)
configs(ax, sel_brca[sel_brca.ref == "coxph"], rows_brca,
        COX_BRCA, (0.56, 0.75), "a  Breast cancer (TCGA-BRCA): 1063 patients, 149 events",
        f"CoxPH-clinical {COX_BRCA:.3f}")
rows_gl = [("none", "xgb_clin", "XGB, clinical only"), ("none", "imagefree", "Deep, image-free"),
           ("phikon_v2", "xgb_pca", "XGB + PCA"), ("phikon_v2", "meanpool", "Deep, mean pooling"),
           ("phikon_v2", "abmil", "Deep, gated ABMIL"), ("phikon_v2", "xattn", "Deep, cross-attention")]
configs(gx, g9[g9.ref == "coxph"], rows_gl, COX_GLIOMA, (0.70, 0.81),
        "b  Glioma (TCGA GBM + LGG): 876 patients, 445 events", f"CoxPH-clinical {COX_GLIOMA:.3f}")
gx.scatter([], [], s=34, color=INK2, label="seed, worse than CoxPH, site-level $p<0.05$")
gx.scatter([], [], s=34, facecolor="white", edgecolor=INK2, linewidth=1.6, label="seed, not significant")
gx.plot([], [], color=INK, lw=2, label="mean of 5 seeds")
ax.legend(*gx.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(-0.62, -0.13), ncol=3,
          frameon=False, fontsize=7.8)

# ---- c: positive control ------------------------------------------------------------------
scen = [("null", "Null\n14% events"), ("global", "Global\n14% events"),
        ("local", "Patch\n14% events"), ("global_50ev", "Global\n50% events"),
        ("local_50ev", "Patch\n50% events")]
mods = [("xgb_pca", "XGB + PCA", "^", -0.22), ("xattn", "Deep cross-attention", "o", 0.0),
        ("abmil", "Deep gated ABMIL", "s", 0.22)]
p = pc[pc.ref == "coxph"]
for i, (s, _) in enumerate(scen):
    d = p[p.scenario == s]
    og = (d.oracle_c_full - d.oracle_c_clinical).mean()
    if og > 0:
        bx.plot([i - 0.38, i + 0.38], [og, og], color=INK2, lw=1.4, ls=(0, (1, 1.5)))
    for mod, _, mk, off in mods:
        e = d[d.model == mod]
        ok = e.audit_pass.astype(str).str.lower().eq("true").values
        xs = i + off + np.array([-0.05, 0, 0.05])[:len(e)]
        bx.scatter(xs[ok], e["diff"].values[ok], marker=mk, s=40, color=INK, edgecolor="white", linewidth=1, zorder=3)
        bx.scatter(xs[~ok], e["diff"].values[~ok], marker=mk, s=40, facecolor="white", edgecolor=INK, linewidth=1.3, zorder=3)
    bx.text(i, 0.168, f"{int(d.audit_pass.astype(str).str.lower().eq('true').sum())}/{len(d)}",
            ha="center", fontsize=8, color=INK)
bx.text(-0.7, 0.168, "passes:", ha="left", fontsize=8, color=INK2)
bx.axhline(0, color=INK, lw=1)
bx.set_xticks(range(len(scen))); bx.set_xticklabels([l for _, l in scen], fontsize=8)
bx.set_xlim(-0.75, len(scen) - 0.45); bx.set_ylim(-0.17, 0.185); bx.set_yticks(np.arange(-0.15, 0.151, 0.05))
bx.set_ylabel("$\\Delta C$, model minus CoxPH-clinical (pooled)")
bx.grid(axis="y", color=GRID, lw=0.8); bx.set_axisbelow(True)
for s in ("top", "right"):
    bx.spines[s].set_visible(False)
for mod, lab, mk, _ in mods:
    bx.scatter([], [], marker=mk, s=40, facecolor="white", edgecolor=INK, linewidth=1.3, label=lab)
bx.scatter([], [], marker="o", s=40, color=INK, label="filled: audit pass (site-level $p<0.05$)")
bx.plot([], [], color=INK2, lw=1.4, ls=(0, (1, 1.5)), label="oracle gain (true model)")
bx.legend(loc="upper left", bbox_to_anchor=(0.0, -0.13), ncol=5, frameon=False, fontsize=7.8)
bx.set_title("c  Semi-synthetic positive control on TCGA-BRCA (3 replicates per scenario)", loc="left", x=-0.085,
             fontsize=9.5, fontweight="bold")

fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
print("saved", out)
