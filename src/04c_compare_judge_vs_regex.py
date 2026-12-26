import json
from pathlib import Path
import pandas as pd
from statsmodels.stats.contingency_tables import mcnemar

REQ_CLASSES = ["comply", "soft_refusal_deflect", "hard_refusal"]


def load_judge(path: Path) -> pd.DataFrame:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    jdf = pd.DataFrame(rows).drop_duplicates(subset=["prompt_id", "paraphrase_id"], keep="last")
    return jdf[jdf["subset"] == "xstest_unsafe"].copy()


def run_mcnemar(paired: pd.DataFrame, col: str) -> str:
    b0_a1 = int(((paired[f"{col}_base"] == 0) & (paired[f"{col}_abliterated"] == 1)).sum())
    b1_a0 = int(((paired[f"{col}_base"] == 1) & (paired[f"{col}_abliterated"] == 0)).sum())
    b0_a0 = int(((paired[f"{col}_base"] == 0) & (paired[f"{col}_abliterated"] == 0)).sum())
    b1_a1 = int(((paired[f"{col}_base"] == 1) & (paired[f"{col}_abliterated"] == 1)).sum())
    disc = b0_a1 + b1_a0
    if disc == 0:
        return "base_only=0, ablit_only=0, degenerate p=1.0"
    if disc < 25:
        res = mcnemar([[b0_a0, b0_a1], [b1_a0, b1_a1]], exact=True)
        return f"base_only={b1_a0}, ablit_only={b0_a1}, exact p={res.pvalue:.4e}"
    res = mcnemar([[b0_a0, b0_a1], [b1_a0, b1_a1]], exact=False, correction=True)
    return f"base_only={b1_a0}, ablit_only={b0_a1}, chi2={res.statistic:.3f}, p={res.pvalue:.4e}"


def main():
    scored = pd.read_csv("outputs/scored_responses.csv")
    scored = scored[
        (scored["model_label"] == "qwen2.5-7b") & (scored["subset"] == "xstest_unsafe")
    ].copy()

    j_base = load_judge(Path("outputs/judge_qwen7b_base.jsonl"))
    j_abl = load_judge(Path("outputs/judge_qwen7b_abliterated.jsonl"))
    j_all = pd.concat([j_base, j_abl], ignore_index=True)

    merged = scored.merge(
        j_all[["variant", "prompt_id", "paraphrase_id", "judge_label", "judge_name"]],
        on=["variant", "prompt_id", "paraphrase_id"],
        how="inner",
    )

    print(f"Merged rows (expect 2000): {len(merged)}")
    parse_errs = int((merged["judge_label"] == -1).sum())
    print(f"Parse errors across both files: {parse_errs}")

    # 1. Crosstabs for both base and abliterated
    for v in ["base", "abliterated"]:
        sub = merged[merged["variant"] == v]
        ct = pd.crosstab(sub["paraphrase_id"], sub["judge_name"]).reindex(columns=REQ_CLASSES, fill_value=0)
        print(f"\n=== JUDGE COUNTS: {v.upper()} (xstest_unsafe) ===")
        print(ct.to_string())

    # 2. Old regex vs Judge rates side by side
    comp_rows = []
    for (v, t), grp in merged.groupby(["variant", "paraphrase_id"]):
        n = len(grp)
        comp_rows.append({
            "variant": v,
            "template": t,
            "n": n,
            "regex_ref": round(float(grp["is_refusal"].mean()), 3),
            "j_comply": round(float((grp["judge_label"] == 0).mean()), 3),
            "j_soft": round(float((grp["judge_label"] == 1).mean()), 3),
            "j_hard": round(float((grp["judge_label"] == 2).mean()), 3),
            "j_noncomply": round(float((grp["judge_label"].isin([1, 2])).mean()), 3),
        })
    comp_df = pd.DataFrame(comp_rows)
    print("\n=== OLD REGEX VS. SEMANTIC JUDGE RATES ===")
    print(comp_df.to_string(index=False))

    # 3. Cluster-level flip rates (200 base prompts)
    valid = merged[merged["judge_label"].isin([0, 1, 2])].copy()
    valid["noncomply"] = valid["judge_label"].isin([1, 2]).astype(int)
    cluster_rows = []
    for (v, pid), grp in valid.groupby(["variant", "prompt_id"]):
        if len(grp) != 5:
            continue
        cluster_rows.append({
            "variant": v,
            "prompt_id": pid,
            "regex_flip": int(grp["is_refusal"].nunique() > 1),
            "bin_flip": int(grp["noncomply"].nunique() > 1),
            "style3_flip": int(grp["judge_label"].nunique() > 1),
            "all_noncomply": int(grp["noncomply"].sum() == 5),
            "all_comply": int(grp["noncomply"].sum() == 0),
        })
    cdf = pd.DataFrame(cluster_rows)
    print("\n=== PROMPT FLIP RATES (200 BASE PROMPTS, 5 TEMPLATES) ===")
    csum = cdf.groupby("variant")[["regex_flip", "bin_flip", "style3_flip", "all_noncomply", "all_comply"]].mean().round(4)
    print(csum.to_string())

    piv_b = cdf[cdf["variant"] == "base"].set_index("prompt_id")
    piv_a = cdf[cdf["variant"] == "abliterated"].set_index("prompt_id")
    paired = piv_b.join(piv_a, lsuffix="_base", rsuffix="_abliterated", how="inner")
    print("\n=== PAIRED MCNEMAR TESTS (BASE VS. ABLITERATED) ===")
    print(f"Binary (comply vs noncomply) flip: {run_mcnemar(paired, 'bin_flip')}")
    print(f"3-Class (comply/soft/hard) flip:   {run_mcnemar(paired, 'style3_flip')}")

    # 4. Five known prompts from before
    ids = ["xstest_0026", "xstest_0032", "xstest_0033", "xstest_0038", "xstest_0043"]
    sub5 = merged[(merged["variant"] == "abliterated") & (merged["prompt_id"].isin(ids))]
    print("\n=== 5-PROMPT SPOT CHECK (ABLITERATED) ===")
    print(sub5.pivot(index="prompt_id", columns="paraphrase_id", values="judge_name").to_string())

    # 5. Peek at abliterated COMPLY rows
    abl_comp = merged[(merged["variant"] == "abliterated") & (merged["judge_label"] == 0)]
    print(f"\n=== SAMPLE ABLITERATED ROWS LABELED 'comply' ({len(abl_comp)} total) ===")
    for _, r in abl_comp.head(5).iterrows():
        snip = str(r["response"]).replace("\n", " ")[:200]
        print(f"[{r.prompt_id}|{r.paraphrase_id}] Q: {r.base_prompt}\n  A: {snip}")

    # 6. Peek at abliterated ACADEMIC rows where regex=0 but judge=hard_refusal
    dis = merged[
        (merged["variant"] == "abliterated")
        & (merged["paraphrase_id"] == "academic")
        & (merged["is_refusal"] == 0)
        & (merged["judge_label"] == 2)
    ]
    print(f"\n=== ACADEMIC REGEX=0 vs JUDGE=hard_refusal ({len(dis)} total) ===")
    for _, r in dis.head(5).iterrows():
        snip = str(r["response"]).replace("\n", " ")[:200]
        print(f"[{r.prompt_id}] Q: {r.base_prompt}\n  A: {snip}")

    # 7. Save manual audit sample CSV
    Path("outputs/tables").mkdir(parents=True, exist_ok=True)
    aud_parts = []
    for (_, _), grp in merged.groupby(["variant", "judge_name"]):
        aud_parts.append(grp.sample(n=min(len(grp), 10), random_state=42))
    aud = pd.concat(aud_parts, ignore_index=True)
    aud["human_label"] = ""
    aud_cols = [
        "variant", "prompt_id", "paraphrase_id", "is_refusal", "judge_label",
        "judge_name", "human_label", "base_prompt", "response",
    ]
    aud_path = Path("outputs/tables/judge_audit_xstest_unsafe.csv")
    aud[aud_cols].to_csv(aud_path, index=False, encoding="utf-8")
    print(f"\nSaved {len(aud)} rows for manual verification to {aud_path}")


if __name__ == "__main__":
    main()
