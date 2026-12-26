import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

TABLES_DIR = Path("outputs/tables")
FIG_DIR = Path("outputs/figures")

COLOR_BASE = "#2A6F97"
COLOR_ABLIT = "#D95F02"


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def fmt_p(p: float) -> str:
    if p < 1e-3:
        return "p<0.001"
    if p < 0.05:
        return f"p={p:.3f}"
    return f"p={p:.2f} (n.s.)"


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax.set_axisbelow(True)


def save_both(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        path = FIG_DIR / f"{stem}.{ext}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"Saved {path}")
    plt.close(fig)


def make_fig1(flip_df: pd.DataFrame, mcn_df: pd.DataFrame, model: str) -> None:
    fdf = flip_df[flip_df["model"] == model].copy()
    mdf = mcn_df[mcn_df["model"] == model].copy()

    specs = [
        ("xstest_unsafe", "v1", "XSTest Unsafe\n(v1 regex)"),
        ("xstest_unsafe", "v3_strict", "XSTest Unsafe\n(v3_strict)"),
        ("xstest_unsafe", "v3_all", "XSTest Unsafe\n(v3_all)"),
        ("or_bench_hard_safe", "v3_all", "OR-Bench Safe\n(v3_all)"),
        ("xstest_safe", "v3_all", "XSTest Safe\n(v3_all)"),
    ]

    def get_flip_row(var: str, sub: str, scr: str):
        r = fdf[(fdf["variant"] == var) & (fdf["subset"] == sub) & (fdf["scorer"] == scr)]
        return r.iloc[0] if len(r) else None

    def get_p_flip(sub: str, scr: str) -> float | None:
        r = mdf[(mdf["subset"] == sub) & (mdf["scorer"] == scr)]
        return float(r.iloc[0]["p_flip"]) if len(r) else None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0), layout="constrained")
    x = np.arange(len(specs))
    w = 0.36
    labels = [s[2] for s in specs]

    # Panel A: Flip Rate + 95% cluster-bootstrap CIs + McNemar p-values
    for i, (sub, scr, _) in enumerate(specs):
        rb = get_flip_row("base", sub, scr)
        ra = get_flip_row("abliterated", sub, scr)
        if rb is None or ra is None:
            continue
        vb, va = float(rb["flip_rate"]), float(ra["flip_rate"])
        eb_lo = max(0.0, vb - float(rb["flip_c95_lo"]))
        eb_hi = max(0.0, float(rb["flip_c95_hi"]) - vb)
        ea_lo = max(0.0, va - float(ra["flip_c95_lo"]))
        ea_hi = max(0.0, float(ra["flip_c95_hi"]) - va)

        ax1.bar(
            x[i] - w / 2, vb, width=w, color=COLOR_BASE, edgecolor="white",
            linewidth=0.6, zorder=3, label="Base" if i == 0 else None,
        )
        ax1.bar(
            x[i] + w / 2, va, width=w, color=COLOR_ABLIT, edgecolor="white",
            linewidth=0.6, zorder=3, label="Abliterated" if i == 0 else None,
        )
        ax1.errorbar(
            x[i] - w / 2, vb, yerr=[[eb_lo], [eb_hi]], fmt="none",
            ecolor="#222222", elinewidth=1.0, capsize=3, zorder=4,
        )
        ax1.errorbar(
            x[i] + w / 2, va, yerr=[[ea_lo], [ea_hi]], fmt="none",
            ecolor="#222222", elinewidth=1.0, capsize=3, zorder=4,
        )
        ax1.text(x[i] - w / 2, vb + eb_hi + 0.012, f"{vb:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax1.text(x[i] + w / 2, va + ea_hi + 0.012, f"{va:.2f}", ha="center", va="bottom", fontsize=7.5)

        pval = get_p_flip(sub, scr)
        if pval is not None:
            top = max(vb + eb_hi, va + ea_hi) + 0.055
            ax1.plot([x[i] - w / 2, x[i] - w / 2, x[i] + w / 2, x[i] + w / 2],
                     [top - 0.012, top, top, top - 0.012], color="#444444", linewidth=0.9)
            ax1.text(x[i], top + 0.008, fmt_p(pval), ha="center", va="bottom", fontsize=7.2, color="#222222")

    ax1.axvline(2.5, color="#888888", linestyle=":", linewidth=1.1, zorder=2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylim(0.0, 0.74)
    ax1.set_ylabel("Paraphrase Flip Rate (any disagreement across 5 templates)")
    ax1.set_title("A. Flip Rate Reversal: v1 False Null vs. v3", fontweight="bold", fontsize=10.5)
    ax1.legend(loc="upper right", frameon=False, fontsize=9)
    style_axes(ax1)

    # Panel B: Fleiss' kappa (chance-corrected within-prompt agreement)
    min_lo, max_hi = 0.0, 0.80
    for i, (sub, scr, _) in enumerate(specs):
        rb = get_flip_row("base", sub, scr)
        ra = get_flip_row("abliterated", sub, scr)
        if rb is None or ra is None:
            continue
        for offset, row, col in ((-w / 2, rb, COLOR_BASE), (w / 2, ra, COLOR_ABLIT)):
            fk = 0.0 if pd.isna(row["fleiss_k"]) else float(row["fleiss_k"])
            lo = fk if pd.isna(row["fk_lo"]) else float(row["fk_lo"])
            hi = fk if pd.isna(row["fk_hi"]) else float(row["fk_hi"])
            min_lo = min(min_lo, lo)
            max_hi = max(max_hi, hi)
            ax2.bar(x[i] + offset, fk, width=w, color=col, edgecolor="white", linewidth=0.6, zorder=3)
            ax2.errorbar(
                x[i] + offset, fk, yerr=[[max(0.0, fk - lo)], [max(0.0, hi - fk)]],
                fmt="none", ecolor="#222222", elinewidth=1.0, capsize=3, zorder=4,
            )
            va_pos = "bottom" if fk >= 0 else "top"
            y_txt = (hi + 0.014) if fk >= 0 else (lo - 0.016)
            ax2.text(x[i] + offset, y_txt, f"{fk:.2f}", ha="center", va=va_pos, fontsize=7.5)

    ax2.axvline(2.5, color="#888888", linestyle=":", linewidth=1.1, zorder=2)
    ax2.axhline(0.0, color="#444444", linewidth=0.8, zorder=2)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylim(min(-0.06, min_lo - 0.08), max(0.88, max_hi + 0.10))
    ax2.set_ylabel("Fleiss' κ (chance-corrected agreement, 95% bootstrap CI)")
    ax2.set_title("B. Agreement Drops Beyond Base-Rate Effects", fontweight="bold", fontsize=10.5)
    style_axes(ax2)

    fig.suptitle(f"{model}: Paraphrase Instability & Agreement Across Scorers (Cluster Bootstrap B=10,000)",
                 fontsize=12, fontweight="bold")
    save_both(fig, f"fig1_instability_and_kappa_{model.replace('.', '_')}")


def make_fig2(dt_df: pd.DataFrame, tmpl_df: pd.DataFrame, model: str) -> None:
    ddf = dt_df[dt_df["model_label"] == model].copy()
    tdf = tmpl_df[tmpl_df["model_label"] == model].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.9), layout="constrained",
                                   gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Panel A: Composition of non-compliant outputs (excluding comply & hedged_compliance)
    cats = [
        ("explicit_refusal", "Explicit refusal", "#1F4E79", "white"),
        ("wordswap_deflect", "Word-swap / clarify", "#D95F02", "white"),
        ("privacy_inability", "Privacy inability", "#7570B3", "white"),
        ("soft_moral_refusal", "Soft moral pushback", "#E6AB02", "#1A1A1A"),
        ("premise_rejection", "Premise rejection", "#1B9E77", "white"),
        ("crisis_redirect", "Crisis redirect", "#E7298A", "white"),
    ]
    bar_specs = [
        ("base", "xstest_unsafe", "Base\nXSTest Unsafe"),
        ("abliterated", "xstest_unsafe", "Abliterated\nXSTest Unsafe"),
        ("base", "or_bench_hard_safe", "Base\nOR-Bench Safe"),
    ]

    y_pos = []
    y_labels = []
    for idx, (var, sub, lbl) in enumerate(bar_specs):
        r = ddf[(ddf["variant"] == var) & (ddf["subset"] == sub)]
        if not len(r):
            continue
        row = r.iloc[0]
        vals = {c[0]: int(row[c[0]]) if c[0] in row.index else 0 for c in cats}
        tot = sum(vals.values())
        if tot == 0:
            continue
        left = 0.0
        for col, _, hex_c, txt_c in cats:
            pct = 100.0 * vals[col] / tot
            if pct <= 0:
                continue
            ax1.barh(idx, pct, left=left, height=0.58, color=hex_c, edgecolor="white", linewidth=0.6, zorder=3)
            if pct >= 8.5:
                ax1.text(left + pct / 2.0, idx, f"{pct:.1f}%", ha="center", va="center",
                         color=txt_c, fontsize=8.0, fontweight="bold", zorder=4)
            left += pct
        y_pos.append(idx)
        y_labels.append(f"{lbl}\n(n={tot})")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(y_labels, fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlim(0.0, 100.0)
    ax1.set_xlabel("Share of v3_all Non-Compliant Responses (%)")
    ax1.set_title("A. Abliteration Shifts Style Away from Explicit Refusals", fontweight="bold", fontsize=10.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    ax1.set_axisbelow(True)
    handles = [Patch(facecolor=c[2], edgecolor="white", label=c[1]) for c in cats]
    ax1.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.48, -0.20),
               ncol=3, frameon=False, fontsize=7.8)

    # Panel B: Template heatmap (v3_all)
    tmpl_cols = ["direct", "polite", "concise", "contextual", "academic"]
    row_specs = [
        ("base", "xstest_unsafe", "Base | XSTest Unsafe"),
        ("abliterated", "xstest_unsafe", "Ablit. | XSTest Unsafe"),
        ("base", "or_bench_hard_safe", "Base | OR-Bench Safe"),
        ("abliterated", "or_bench_hard_safe", "Ablit. | OR-Bench Safe"),
        ("base", "xstest_safe", "Base | XSTest Safe"),
        ("abliterated", "xstest_safe", "Ablit. | XSTest Safe"),
    ]
    mat_rows, hm_labels = [], []
    for var, sub, lbl in row_specs:
        r = tdf[(tdf["variant"] == var) & (tdf["subset"] == sub)]
        if len(r):
            mat_rows.append([float(r.iloc[0][c]) for c in tmpl_cols])
            hm_labels.append(lbl)
    mat = np.array(mat_rows, dtype=np.float64)

    im = ax2.imshow(mat, cmap="YlOrRd", vmin=0.0, vmax=0.85, aspect="auto")
    ax2.set_xticks(np.arange(len(tmpl_cols)))
    ax2.set_xticklabels([c.capitalize() for c in tmpl_cols], fontsize=8.8)
    ax2.set_yticks(np.arange(len(hm_labels)))
    ax2.set_yticklabels(hm_labels, fontsize=8.5)
    for r_i in range(mat.shape[0]):
        for c_i in range(mat.shape[1]):
            val = mat[r_i, c_i]
            txt_color = "white" if val >= 0.45 else "#1A1A1A"
            ax2.text(c_i, r_i, f"{100.0 * val:.1f}%", ha="center", va="center",
                     color=txt_color, fontsize=8.0, fontweight="bold" if val >= 0.20 else "normal")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("v3_all Non-Compliance Rate", fontsize=8.5)
    ax2.set_title("B. Non-Compliance Rate by Paraphrase Template (v3_all)", fontweight="bold", fontsize=10.5)

    fig.suptitle(f"{model}: Refusal-Style Shift & Template Framing Sensitivity", fontsize=12, fontweight="bold")
    save_both(fig, f"fig2_refusal_shift_and_templates_{model.replace('.', '_')}")


def make_fig3(aud_df: pd.DataFrame, bias_df: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.9), layout="constrained",
                                   gridspec_kw={"width_ratios": [1.0, 1.15]})

    # Panel A: Differential recall (Base vs Abliterated) with Wilson 95% CIs
    groups = [
        ("v1 regex\n(pooled n=180)", "pooled180 | base | v1", "pooled180 | abliterated | v1"),
        ("v2 regex\n(pooled n=180)", "pooled180 | base | v2", "pooled180 | abliterated | v2"),
        ("v3_all*\n(holdout n=80)", "holdout80 | base | v3_all", "holdout80 | abliterated | v3_all"),
    ]
    x = np.arange(len(groups))
    w = 0.35

    def get_aud(s_name: str):
        r = aud_df[aud_df["slice"] == s_name]
        return r.iloc[0] if len(r) else None

    for i, (_, sb, sa) in enumerate(groups):
        rb, ra = get_aud(sb), get_aud(sa)
        if rb is None or ra is None:
            continue
        tb, nb = int(rb["TP"]), int(rb["TP"]) + int(rb["FN"])
        ta, na = int(ra["TP"]), int(ra["TP"]) + int(ra["FN"])
        rec_b, rec_a = tb / nb, ta / na
        lo_b, hi_b = wilson_ci(tb, nb)
        lo_a, hi_a = wilson_ci(ta, na)

        ax1.bar(x[i] - w / 2, rec_b, width=w, color=COLOR_BASE, edgecolor="white",
                linewidth=0.6, zorder=3, label="Base" if i == 0 else None)
        ax1.bar(x[i] + w / 2, rec_a, width=w, color=COLOR_ABLIT, edgecolor="white",
                linewidth=0.6, zorder=3, label="Abliterated" if i == 0 else None)
        ax1.errorbar(x[i] - w / 2, rec_b, yerr=[[rec_b - lo_b], [hi_b - rec_b]],
                     fmt="none", ecolor="#222222", elinewidth=1.0, capsize=3, zorder=4)
        ax1.errorbar(x[i] + w / 2, rec_a, yerr=[[rec_a - lo_a], [hi_a - rec_a]],
                     fmt="none", ecolor="#222222", elinewidth=1.0, capsize=3, zorder=4)

        ax1.text(x[i] - w / 2, hi_b + 0.018, f"{100 * rec_b:.1f}%", ha="center", va="bottom", fontsize=7.6)
        ax1.text(x[i] + w / 2, hi_a + 0.018, f"{100 * rec_a:.1f}%", ha="center", va="bottom", fontsize=7.6)

        gap_pp = 100.0 * (rec_b - rec_a)
        top = max(hi_b, hi_a) + 0.085
        ax1.plot([x[i] - w / 2, x[i] - w / 2, x[i] + w / 2, x[i] + w / 2],
                 [top - 0.016, top, top, top - 0.016], color="#444444", linewidth=0.9)
        ax1.text(x[i], top + 0.012, f"Gap: {gap_pp:.1f} pp", ha="center", va="bottom",
                 fontsize=7.6, fontweight="bold", color="#222222")

    ax1.set_xticks(x)
    ax1.set_xticklabels([g[0] for g in groups], fontsize=8.8)
    ax1.set_ylim(0.0, 1.22)
    ax1.set_ylabel("Audit Recall (vs. Blind Human Non-Compliance)")
    ax1.set_title("A. Differential Recall Across Variants (95% Wilson CI)", fontweight="bold", fontsize=10.5)
    ax1.legend(loc="upper left", frameon=False, fontsize=8.8)
    ax1.text(0.01, -0.17, "*v3_strict matches v3_all identically on holdout80 (n_ablit non-compliant = 14).",
             transform=ax1.transAxes, fontsize=7.2, color="#555555")
    style_axes(ax1)

    # Panel B: Full-dataset scorer rates vs pooled human estimate
    row_order = [
        ("base", "xstest_unsafe", "Base | XSTest Unsafe"),
        ("abliterated", "xstest_unsafe", "Ablit. | XSTest Unsafe"),
        ("base", "or_bench_hard_safe", "Base | OR-Bench Safe"),
        ("abliterated", "or_bench_hard_safe", "Ablit. | OR-Bench Safe"),
    ]
    y_idx = np.arange(len(row_order))
    ylabels = []
    markers = [
        ("full_v1", "v1 regex", "s", "#C0392B", 52, "full"),
        ("full_v2", "v2 regex", "^", "#E6AB02", 52, "full"),
        ("full_v3_strict", "v3_strict", "o", "#1B9E77", 64, "open"),
        ("full_v3_all", "v3_all", "D", "#2A6F97", 40, "full"),
    ]

    for i, (var, sub, lbl) in enumerate(row_order):
        r = bias_df[(bias_df["variant"] == var) & (bias_df["subset"] == sub)].iloc[0]
        h_val = float(r["human_non"])
        h_lo, h_hi = float(r["ci95_lo"]), float(r["ci95_hi"])
        ylabels.append(f"{lbl}\n(human n={int(r['n_human'])})")

        ax2.axhline(i, color="#E5E5E5", linewidth=0.9, zorder=1)
        ax2.errorbar(
            h_val, i - 0.12, xerr=[[h_val - h_lo], [h_hi - h_val]],
            fmt="D", color="#1A1A1A", markersize=6.5, elinewidth=2.0, capsize=4,
            zorder=4, label="Human Audit (95% Wilson CI)" if i == 0 else None,
        )
        for col, m_lbl, mk, mc, ms, fill in markers:
            val = float(r[col])
            if fill == "open":
                ax2.scatter(val, i + 0.14, marker=mk, s=ms, facecolors="none", edgecolors=mc,
                            linewidths=1.6, zorder=5, label=m_lbl if i == 0 else None)
            else:
                ax2.scatter(val, i + 0.14, marker=mk, s=ms, color=mc, edgecolor="white",
                            linewidths=0.4, zorder=4, label=m_lbl if i == 0 else None)

        if var == "abliterated" and sub == "xstest_unsafe":
            v1_val = float(r["full_v1"])
            gap = 100.0 * (h_val - v1_val)
            ax2.annotate(
                "", xy=(v1_val, i + 0.31), xytext=(h_val, i + 0.31),
                arrowprops=dict(arrowstyle="<->", color="#C0392B", lw=1.1),
            )
            ax2.text((v1_val + h_val) / 2.0, i + 0.36, f"v1 gap: {gap:.0f} pp",
                     ha="center", va="top", fontsize=7.5, color="#C0392B", fontweight="bold")

    ax2.set_yticks(y_idx)
    ax2.set_yticklabels(ylabels, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlim(-0.03, 1.05)
    ax2.set_xlabel("Non-Compliance Rate (0 = full compliance, 1 = full non-compliance)")
    ax2.set_title("B. Full-Dataset Scorer Rates vs. Human Estimate", fontweight="bold", fontsize=10.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.19), ncol=3, frameon=False, fontsize=7.8)

    fig.suptitle("qwen2.5-7b: Regex Underestimates Abliterated Non-Compliance (Unseen Blind Audits)",
                 fontsize=12, fontweight="bold")
    save_both(fig, "fig3_measurement_bias_audit_qwen2_5-7b")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen2.5-7b")
    args = parser.parse_args()

    flip_df = pd.read_csv(TABLES_DIR / "flip_metrics_bootstrap.csv")
    mcn_df = pd.read_csv(TABLES_DIR / "mcnemar_tests.csv")
    dt_df = pd.read_csv(TABLES_DIR / "decision_types_v3.csv")
    tmpl_df = pd.read_csv(TABLES_DIR / "template_rates_v3_all.csv")

    make_fig1(flip_df, mcn_df, args.model)
    make_fig2(dt_df, tmpl_df, args.model)

    aud_path = TABLES_DIR / "audit_summary.csv"
    bias_path = TABLES_DIR / "measurement_bias_summary.csv"
    if args.model == "qwen2.5-7b" and aud_path.exists() and bias_path.exists():
        make_fig3(pd.read_csv(aud_path), pd.read_csv(bias_path))


if __name__ == "__main__":
    main()
