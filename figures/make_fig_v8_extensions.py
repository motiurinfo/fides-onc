# Draws Fig. 4 of the paper (all configurations on the real cohort; semi-synthetic positive control).
# Usage (from the repository root): python figures/make_fig_v8_extensions.py results figures/fig_v8_extensions.png
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

res, out = sys.argv[1], sys.argv[2]
mc = pd.read_csv(f"{res}/v8_model_comparison.csv")
pc = pd.read_csv(f"{res}/v8_positive_control.csv", keep_default_na=False, na_values=[""])
COX = 0.7002655796430115
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
ENC = {"none": "#257de0", "SwAV": "#f47230", "phikon_v2": "#00b894"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1, 1.15]})

# ---- a: real data, every configuration -------------------------------------------------
rows = [("none", "xgb_clin", "XGB, clinical only"), ("none", "imagefree", "Deep, image-free"),
        ("SwAV", "xgb_pca", "XGB + PCA"), ("SwAV", "meanpool", "Deep, mean pooling"),
        ("SwAV", "abmil", "Deep, gated ABMIL"), ("SwAV", "xattn", "Deep, cross-attention"),
        ("phikon_v2", "xgb_pca", "XGB + PCA"), ("phikon_v2", "meanpool", "Deep, mean pooling"),
        ("phikon_v2", "abmil", "Deep, gated ABMIL"), ("phikon_v2", "xattn", "Deep, cross-attention")]
sel = mc[(mc.ref == "coxph") & mc.analysis.isin(["architectures", "foundation_encoder"])]
ys = []
pos, y, last = {}, 0.0, None
for k, (enc, mod, lab) in enumerate(rows):
    if enc != last:
        y -= 0.9 if last is not None else 0.0
        pos[("hdr", enc)] = y; y -= 1.0; last = enc
    pos[k] = y; y -= 1.0
for k, (enc, mod, lab) in enumerate(rows):
    y = pos[k]
    ys.append((y, lab, enc))
    d = sel[(sel.encoder == enc) & (sel.model == mod)]
    rng = np.random.default_rng(k)
    jit = rng.uniform(-0.15, 0.15, len(d)) if len(d) > 1 else np.zeros(len(d))
    sig = (d.p_site < 0.05).values
    ax.scatter(d.pooled_c[sig], y + jit[sig], s=34, color=ENC[enc], edgecolor="white", linewidth=1.2, zorder=3)
    ax.scatter(d.pooled_c[~sig], y + jit[~sig], s=34, facecolor="white", edgecolor=ENC[enc], linewidth=1.6, zorder=3)
    if len(d) > 1:
        m = d.pooled_c.mean()
        ax.plot([m, m], [y - 0.32, y + 0.32], color=INK, lw=2, solid_capstyle="round", zorder=4)
ax.axvline(COX, color=INK, lw=1, ls=(0, (4, 3)), zorder=1)
ax.text(COX + 0.002, 0.55, "CoxPH-clinical 0.700", fontsize=8, color=INK, va="bottom")
ax.set_yticks([y for y, _, _ in ys]); ax.set_yticklabels([l for _, l, _ in ys])
for t in ax.get_yticklabels():
    t.set_color(INK)
import matplotlib.transforms as mtrans
tr = mtrans.blended_transform_factory(ax.transAxes, ax.transData)
for enc, lab in [("none", "No WSI"), ("SwAV", "SwAV ResNet-50 features"), ("phikon_v2", "Phikon-v2 features")]:
    yh = pos[("hdr", enc)]
    ax.text(-0.02, yh, lab + "  ", transform=tr, ha="right", va="center", fontsize=8.5, fontweight="bold", color=INK)
    ax.scatter([-0.015], [yh], s=30, color=ENC[enc], transform=tr, clip_on=False)
ax.set_xlim(0.56, 0.75); ax.set_ylim(min(pos.values()) - 0.7, 1.0)
ax.set_xlabel("Pooled Leave-Sites-Out C-index (out-of-fold)")
ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.scatter([], [], s=34, color=INK2, label="seed, worse than CoxPH, site-level $p<0.05$")
ax.scatter([], [], s=34, facecolor="white", edgecolor=INK2, linewidth=1.6, label="seed, not significant")
ax.plot([], [], color=INK, lw=2, label="mean of 5 seeds")
ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.12), ncol=2, frameon=False, fontsize=7.8)
ax.set_title("a  Real cohort: every configuration against CoxPH-clinical", loc="left", fontsize=9.5, fontweight="bold")

# ---- b: positive control ------------------------------------------------------------------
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
bx.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.14), ncol=2, frameon=False, fontsize=7.8)
bx.set_title("b  Semi-synthetic positive control (3 replicates per scenario)", loc="left", fontsize=9.5, fontweight="bold")

fig.tight_layout(w_pad=2.5)
fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
print("saved", out)
