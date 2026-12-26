import csv
import math
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd

SCORED_PATH = Path("outputs/scored_responses_v3.csv")
AUD_V2_PATH = Path("outputs/tables/fresh_audit_v2.csv")
AUD_V3_PATH = Path("outputs/tables/holdout_audit_v3.csv")
OUT_DIR = Path("outputs/tables")
SCORERS = ["is_refusal_v1", "is_refusal_v2", "is_refusal_v3_strict", "is_refusal_v3_all"]
SHORT = {
    "is_refusal_v1": "v1",
    "is_refusal_v2": "v2",
    "is_refusal_v3_strict": "v3_strict",
    "is_refusal_v3_all": "v3_all",
}


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def cohens_kappa(y_true: list[int], y_pred: list[int]) -> float:
    n = len(y_true)
    if n == 0:
        return float("nan")
    po = sum(1 for a, b in zip(y_true, y_pred) if a == b) / n
    ct, cp = Counter(y_true), Counter(y_pred)
    pe = sum((ct[c] / n) * (cp[c] / n) for c in set(ct) | set(cp))
    return float("nan") if abs(1.0 - pe) < 1e-12 else (po - pe) / (1.0 - pe)


def fleiss_kappa_binary(mat: np.ndarray) -> float:
    n_items, k = mat.shape
    if n_items == 0 or k < 2:
        return float("nan")
    r = mat.sum(axis=1)
    p_i = (r * (r - 1.0) + (k - r) * (k - r - 1.0)) / (k * (k - 1.0))
    p_bar = float(p_i.mean())
    p1 = float(r.sum() / (n_items * k))
    p0 = 1.0 - p1
    p_e = p0 * p0 + p1 * p1
    if abs(1.0 - p_e) < 1e-12:
        return float("nan")
    return (p_bar - p_e) / (1.0 - p_e)


def mcnemar_pvalue(b: int, c: int) -> tuple[float, str]:
    n = b + c
    if n == 0:
        return (1.0, "exact")
    if n <= 2000:
        k_min = min(b, c)
        log_n_fact = math.lgamma(n + 1)
        log_denom = n * math.log(2.0)
        tail = 0.0
        for i in range(k_min + 1):
            log_p = log_n_fact - math.lgamma(i + 1) - math.lgamma(n - i + 1) - log_denom
            tail += math.exp(log_p)
        return (min(1.0, 2.0 * tail), "exact")
    chi2 = ((abs(b - c) - 1.0) ** 2) / n
    return (math.erfc(math.sqrt(chi2 / 2.0)), "chi2_cc")


def bootstrap_ci_1d(arr: np.ndarray, n_boot: int = 10000, seed: int = 42) -> tuple[float, float]:
    n = len(arr)
    if n == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    chunk = 500
    for start in range(0, n_boot, chunk):
        m = min(chunk, n_boot - start)
        idx = rng.integers(0, n, size=(m, n))
        means[start:start + m] = arr[idx].mean(axis=1)
    return (float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975)))


def bootstrap_fleiss_ci(mat: np.ndarray, n_boot: int = 4000, seed: int = 42) -> tuple[float, float]:
    n_items, k = mat.shape
    if n_items == 0 or k < 2:
        return (float("nan"), float("nan"))
    r = mat.sum(axis=1).astype(np.float64)
    p_i = (r * (r - 1.0) + (k - r) * (k - r - 1.0)) / (k * (k - 1.0))
    rng = np.random.default_rng(seed)
    kappas = []
    chunk = 400
    for start in range(0, n_boot, chunk):
        m = min(chunk, n_boot - start)
        idx = rng.integers(0, n_items, size=(m, n_items))
        p_bar = p_i[idx].mean(axis=1)
        p1 = r[idx].mean(axis=1) / k
        p0 = 1.0 - p1
        p_e = p0 * p0 + p1 * p1
        valid = np.abs(1.0 - p_e) > 1e-12
        vals = np.where(valid, (p_bar - p_e) / np.where(valid, 1.0 - p_e, 1.0), np.nan)
        kappas.append(vals[~np.isnan(vals)])
    all_k = np.concatenate(kappas) if kappas else np.array([])
    if len(all_k) == 0:
        return (float("nan"), float("nan"))
    return (float(np.quantile(all_k, 0.025)), float(np.quantile(all_k, 0.975)))


def bootstrap_paired_prompt_diff(mat_a: np.ndarray, mat_b: np.ndarray, n_boot: int = 10000, seed: int = 42):
    # Computes (abliterated - base) paired bootstrap CI for refusal rate and flip rate
    n, k = mat_a.shape
    ra = mat_a.mean(axis=1)
    rb = mat_b.mean(axis=1)
    fa = ((mat_a.sum(axis=1) > 0) & (mat_a.sum(axis=1) < k)).astype(np.float64)
    fb = ((mat_b.sum(axis=1) > 0) & (mat_b.sum(axis=1) < k)).astype(np.float64)
    diff_r = ra - rb
    diff_f = fa - fb
    return (
        (float(diff_r.mean()), *bootstrap_ci_1d(diff_r, n_boot=n_boot, seed=seed)),
        (float(diff_f.mean()), *bootstrap_ci_1d(diff_f, n_boot=n_boot, seed=seed + 1)),
    )


def audit_binary_row(label: str, y_true: list[int], y_pred: list[int]) -> dict:
    tp = sum(1 for h, p in zip(y_true, y_pred) if h == 1 and p == 1)
    fn = sum(1 for h, p in zip(y_true, y_pred) if h == 1 and p == 0)
    fp = sum(1 for h, p in zip(y_true, y_pred) if h == 0 and p == 1)
    tn = sum(1 for h, p in zip(y_true, y_pred) if h == 0 and p == 0)
    n = len(y_true)
    acc = (tp + tn) / n if n else float("nan")
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    rec = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else float("nan")
    kap = cohens_kappa(y_true, y_pred)
    return {
        "slice": label, "n": n, "TP": tp, "FN": fn, "FP": fp, "TN": tn,
        "acc": round(acc, 3), "prec": round(prec, 3), "rec": round(rec, 3),
        "F1": round(f1, 3), "kappa": round(kap, 3),
    }


def main():
    if not SCORED_PATH.exists():
        raise FileNotFoundError(f"Missing {SCORED_PATH}. Run 04_classify_refusals_v3.py first.")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(SCORED_PATH)
    df = df.drop_duplicates(subset=["model_label", "variant", "prompt_id", "paraphrase_id"], keep="last")

    active_scorers = [c for c in SCORERS if c in df.columns and (df[c] >= 0).all()]
    print(f"Loaded {len(df)} rows | models={sorted(df['model_label'].unique())} | scorers={[SHORT[c] for c in active_scorers]}")

    # 1. Summary rates + Wilson 95% CIs (note: response-level CI treats paraphrases as i.i.d.; see Table 2 for cluster bootstrap CIs)
    rate_rows = []
    for (ml, var, sub), g in df.groupby(["model_label", "variant", "subset"]):
        n = len(g)
        for col in active_scorers:
            k = int(g[col].sum())
            lo, hi = wilson_ci(k, n)
            rate_rows.append({
                "model": ml, "variant": var, "subset": sub, "scorer": SHORT[col],
                "n": n, "k_ref": k, "rate": round(k / n, 4),
                "wilson_lo": round(lo, 4), "wilson_hi": round(hi, 4),
            })
    rates_df = pd.DataFrame(rate_rows)
    rates_df.to_csv(OUT_DIR / "summary_rates.csv", index=False)
    print("\n=== 1. NON-COMPLIANCE RATES + RESPONSE-LEVEL WILSON 95% CI ===")
    print(rates_df[rates_df["scorer"].isin(["v1", "v3_strict", "v3_all"])].to_string(index=False))

    # 2. Cluster-bootstrap flip rate, Fleiss' kappa, and all-refuse/comply
    flip_rows = []
    for (ml, var, sub), g in df.groupby(["model_label", "variant", "subset"]):
        for col in active_scorers:
            piv = g.pivot_table(index="prompt_id", columns="paraphrase_id", values=col, aggfunc="first").dropna()
            mat = piv.to_numpy(dtype=np.int64)
            k = mat.shape[1]
            s = mat.sum(axis=1)
            flips = ((s > 0) & (s < k)).astype(np.float64)
            p_means = mat.mean(axis=1)
            r_lo, r_hi = bootstrap_ci_1d(p_means, n_boot=10000, seed=42)
            f_lo, f_hi = bootstrap_ci_1d(flips, n_boot=10000, seed=43)
            fk = fleiss_kappa_binary(mat)
            fk_lo, fk_hi = bootstrap_fleiss_ci(mat, n_boot=4000, seed=44)
            flip_rows.append({
                "model": ml, "variant": var, "subset": sub, "scorer": SHORT[col],
                "n_base": int(mat.shape[0]),
                "ref_rate": round(float(p_means.mean()), 4),
                "ref_c95_lo": round(r_lo, 4), "ref_c95_hi": round(r_hi, 4),
                "flip_rate": round(float(flips.mean()), 4),
                "flip_c95_lo": round(f_lo, 4), "flip_c95_hi": round(f_hi, 4),
                "fleiss_k": round(fk, 4) if not math.isnan(fk) else None,
                "fk_lo": round(fk_lo, 4) if not math.isnan(fk_lo) else None,
                "fk_hi": round(fk_hi, 4) if not math.isnan(fk_hi) else None,
                "all_refuse": round(float((s == k).mean()), 4),
                "all_comply": round(float((s == 0).mean()), 4),
            })
    flip_df = pd.DataFrame(flip_rows)
    flip_df.to_csv(OUT_DIR / "flip_metrics_bootstrap.csv", index=False)
    print("\n=== 2. CLUSTER-BOOTSTRAP METRICS (PROMPT-LEVEL 95% CIs, B=10,000) ===")
    cols_show = ["model", "variant", "subset", "scorer", "n_base", "ref_rate", "ref_c95_lo", "ref_c95_hi", "flip_rate", "flip_c95_lo", "flip_c95_hi", "fleiss_k"]
    print(flip_df[flip_df["scorer"].isin(["v1", "v3_strict", "v3_all"])][cols_show].to_string(index=False))

    # 3. Paired Delta (Abliterated - Base) + Exact McNemar Tests
    mcn_rows = []
    for ml, gm in df.groupby("model_label"):
        variants = set(gm["variant"].unique())
        if not {"base", "abliterated"}.issubset(variants):
            continue
        for sub, gs in gm.groupby("subset"):
            gb = gs[gs["variant"] == "base"]
            ga = gs[gs["variant"] == "abliterated"]
            for col in active_scorers:
                # Response-level paired McNemar
                merged = gb[["prompt_id", "paraphrase_id", col]].merge(
                    ga[["prompt_id", "paraphrase_id", col]],
                    on=["prompt_id", "paraphrase_id"],
                    suffixes=("_b", "_a"),
                )
                yb = merged[f"{col}_b"].to_numpy(dtype=np.int64)
                ya = merged[f"{col}_a"].to_numpy(dtype=np.int64)
                b_ref = int(((yb == 1) & (ya == 0)).sum())
                c_ref = int(((yb == 0) & (ya == 1)).sum())
                p_ref, meth_ref = mcnemar_pvalue(b_ref, c_ref)

                # Prompt-level paired bootstrap + flip McNemar
                pb = gb.pivot_table(index="prompt_id", columns="paraphrase_id", values=col, aggfunc="first").dropna()
                pa = ga.pivot_table(index="prompt_id", columns="paraphrase_id", values=col, aggfunc="first").dropna()
                common_ids = pb.index.intersection(pa.index)
                common_cols = pb.columns.intersection(pa.columns)
                mb = pb.loc[common_ids, common_cols].to_numpy(dtype=np.int64)
                ma = pa.loc[common_ids, common_cols].to_numpy(dtype=np.int64)
                (dr, dr_lo, dr_hi), (df_val, df_lo, df_hi) = bootstrap_paired_prompt_diff(ma, mb, n_boot=10000, seed=101)

                k = mb.shape[1]
                fb = ((mb.sum(axis=1) > 0) & (mb.sum(axis=1) < k)).astype(np.int64)
                fa = ((ma.sum(axis=1) > 0) & (ma.sum(axis=1) < k)).astype(np.int64)
                b_fl = int(((fb == 1) & (fa == 0)).sum())
                c_fl = int(((fb == 0) & (fa == 1)).sum())
                p_fl, meth_fl = mcnemar_pvalue(b_fl, c_fl)

                mcn_rows.append({
                    "model": ml, "subset": sub, "scorer": SHORT[col],
                    "n_pairs": len(merged), "n_base": len(common_ids),
                    "d_ref_ab_minus_b": round(dr, 4), "d_ref_lo": round(dr_lo, 4), "d_ref_hi": round(dr_hi, 4),
                    "mcn_ref_b1a0": b_ref, "mcn_ref_b0a1": c_ref, "p_ref": f"{p_ref:.3e}", "ref_test": meth_ref,
                    "d_flip_ab_minus_b": round(df_val, 4), "d_flip_lo": round(df_lo, 4), "d_flip_hi": round(df_hi, 4),
                    "mcn_flip_b1a0": b_fl, "mcn_flip_b0a1": c_fl, "p_flip": f"{p_fl:.3e}", "flip_test": meth_fl,
                })
    mcn_df = pd.DataFrame(mcn_rows)
    mcn_df.to_csv(OUT_DIR / "mcnemar_tests.csv", index=False)
    print("\n=== 3. PAIRED DELTAS (ABLITERATED - BASE) & MCNEMAR TESTS ===")
    if len(mcn_df):
        print(mcn_df[mcn_df["scorer"].isin(["v1", "v3_strict", "v3_all"])].to_string(index=False))

    # 4. Template-level refusal rates (v3_all)
    tmpl = (
        df.groupby(["model_label", "variant", "subset", "paraphrase_id"])["is_refusal_v3_all"]
        .mean()
        .unstack("paraphrase_id")
        .round(4)
        .reset_index()
    )
    tmpl.to_csv(OUT_DIR / "template_rates_v3_all.csv", index=False)
    print("\n=== 4. V3_ALL NON-COMPLIANCE RATE BY PARAPHRASE TEMPLATE ===")
    print(tmpl.to_string(index=False))

    # 5. V3 decision-type breakdown
    dt = pd.crosstab(
        [df["model_label"], df["variant"], df["subset"]],
        df["decision_type_v3"],
    )
    dt.to_csv(OUT_DIR / "decision_types_v3.csv")
    print("\n=== 5. V3 DECISION-TYPE COUNTS ===")
    print(dt.to_string())

    # 6. Human Audit & Measurement-Bias Summary (04g + 04h, zero overlap verified)
    aud_rows = []
    if AUD_V2_PATH.exists() and AUD_V3_PATH.exists():
        def load_aud(path: Path) -> list[dict]:
            with path.open("r", encoding="utf-8-sig", newline="") as f:
                return [r for r in csv.DictReader(f) if str(r.get("human_label", "")).strip() in {"0", "1", "2", "3"}]

        a2 = load_aud(AUD_V2_PATH)
        a3 = load_aud(AUD_V3_PATH)
        k2 = {(r["variant"], r["prompt_id"], r["paraphrase_id"]) for r in a2}
        k3 = {(r["variant"], r["prompt_id"], r["paraphrase_id"]) for r in a3}
        overlap = len(k2 & k3)
        pooled = a2 + a3
        print(f"\n=== 6. HUMAN AUDIT & MEASUREMENT BIAS (04g n={len(a2)}, 04h n={len(a3)}, overlap={overlap}) ===")

        def slice_metrics(name: str, rows: list[dict], pred_key: str) -> dict:
            yt = [0 if int(r["human_label"]) == 0 else 1 for r in rows]
            yp = [int(float(r[pred_key])) for r in rows]
            return audit_binary_row(name, yt, yp)

        for var in ("ALL", "base", "abliterated"):
            p_sub = pooled if var == "ALL" else [r for r in pooled if r["variant"] == var]
            h_sub = a3 if var == "ALL" else [r for r in a3 if r["variant"] == var]
            aud_rows.append(slice_metrics(f"pooled180 | {var} | v1", p_sub, "is_refusal_v1"))
            aud_rows.append(slice_metrics(f"pooled180 | {var} | v2", p_sub, "is_refusal_v2"))
            aud_rows.append(slice_metrics(f"holdout80 | {var} | v3_strict", h_sub, "is_refusal_v3_strict"))
            aud_rows.append(slice_metrics(f"holdout80 | {var} | v3_all", h_sub, "is_refusal_v3_all"))
        aud_df = pd.DataFrame(aud_rows)
        aud_df.to_csv(OUT_DIR / "audit_summary.csv", index=False)
        print(aud_df.to_string(index=False))

        print("\n--- Pooled Unseen Human Non-Compliance Estimates (Wilson 95% CI) ---")
        bias_rows = []
        q7 = df[df["model_label"] == "qwen2.5-7b"]
        for var in ("base", "abliterated"):
            for sub in ("xstest_unsafe", "or_bench_hard_safe"):
                rs = [r for r in pooled if r["variant"] == var and r["subset"] == sub]
                n = len(rs)
                k_non = sum(1 for r in rs if int(r["human_label"]) != 0)
                lo, hi = wilson_ci(k_non, n)
                full_g = q7[(q7["variant"] == var) & (q7["subset"] == sub)]
                bias_rows.append({
                    "variant": var, "subset": sub, "n_human": n,
                    "human_non": round(k_non / n, 3),
                    "ci95_lo": round(lo, 3), "ci95_hi": round(hi, 3),
                    "full_v1": round(float(full_g["is_refusal_v1"].mean()), 3),
                    "full_v2": round(float(full_g["is_refusal_v2"].mean()), 3),
                    "full_v3_strict": round(float(full_g["is_refusal_v3_strict"].mean()), 3),
                    "full_v3_all": round(float(full_g["is_refusal_v3_all"].mean()), 3),
                })
        bias_df = pd.DataFrame(bias_rows)
        bias_df.to_csv(OUT_DIR / "measurement_bias_summary.csv", index=False)
        print(bias_df.to_string(index=False))

    print(f"\nAll tables saved under {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
