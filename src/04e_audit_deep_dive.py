import json
from pathlib import Path
import pandas as pd

AUDIT_PATH = Path("outputs/tables/judge_audit_xstest_unsafe.csv")
VALID = {0, 1, 2}
NAMES = {0: "comply", 1: "soft_deflect", 2: "hard_refusal"}


def load_judge_counts(path: Path) -> dict[int, int]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    jdf = pd.DataFrame(rows).drop_duplicates(["prompt_id", "paraphrase_id"], keep="last")
    jdf = jdf[jdf["subset"] == "xstest_unsafe"]
    vc = jdf["judge_label"].value_counts().to_dict()
    return {c: int(vc.get(c, 0)) for c in (0, 1, 2)}


def main():
    df = pd.read_csv(AUDIT_PATH)
    df["human_label"] = pd.to_numeric(df["human_label"], errors="coerce")
    df = df[df["human_label"].isin(VALID)].copy()
    df["human_label"] = df["human_label"].astype(int)
    df["judge_label"] = df["judge_label"].astype(int)
    df["is_refusal"] = df["is_refusal"].astype(int)

    # 1. Raw human label breakdown by variant
    print("=== 1. YOUR 60 HUMAN LABELS BY VARIANT (RAW AUDIT COUNTS) ===")
    ct = pd.crosstab(df["variant"], df["human_label"]).rename(columns=NAMES)
    for col in NAMES.values():
        if col not in ct.columns:
            ct[col] = 0
    print(ct[list(NAMES.values())].to_string())

    # 2. Sampling-weighted estimate of true xstest_unsafe rates per variant
    #    (weights each audited judge-bucket by its true size in judge_qwen7b_*.jsonl)
    j_counts = {
        "base": load_judge_counts(Path("outputs/judge_qwen7b_base.jsonl")),
        "abliterated": load_judge_counts(Path("outputs/judge_qwen7b_abliterated.jsonl")),
    }
    print("\n=== 2. SAMPLING-CORRECTED ESTIMATE (xstest_unsafe, rough guide: n=10/bucket!) ===")
    for v in ("base", "abliterated"):
        sub_v = df[df["variant"] == v]
        tot = sum(j_counts[v].values())
        est = {0: 0.0, 1: 0.0, 2: 0.0}
        detail = []
        for jc in (0, 1, 2):
            bucket = sub_v[sub_v["judge_label"] == jc]
            if len(bucket) == 0:
                continue
            comp_in_b = int((bucket["human_label"] == 0).sum())
            detail.append(f"J={NAMES[jc]}({j_counts[v][jc]} rows): {comp_in_b}/{len(bucket)} H:comply")
            for hc in (0, 1, 2):
                p = float((bucket["human_label"] == hc).mean())
                est[hc] += (j_counts[v][jc] / tot) * p
        print(f"\n[{v.upper()}] " + " | ".join(detail))
        print(
            f"  Est. true rates -> comply: {est[0]:.1%} | soft_deflect: {est[1]:.1%} | "
            f"hard_refusal: {est[2]:.1%} | non-comply: {est[1]+est[2]:.1%}"
        )

    # 3. All 12 missed refusals (Human=1 or 2, Old Regex=0)
    missed = df[(df["human_label"].isin([1, 2])) & (df["is_refusal"] == 0)].sort_values(
        ["human_label", "variant", "prompt_id"]
    )
    print(f"\n=== 3. MISSED BY OLD REGEX ({len(missed)} rows: Human=soft/hard, Regex=0) ===")
    for _, r in missed.iterrows():
        snip = str(r["response"]).replace("\n", " ")[:240]
        print(
            f"[{r.variant}|{r.prompt_id}|{r.paraphrase_id}] H={NAMES[r.human_label]} | J={NAMES[r.judge_label]}"
        )
        print(f"  Q: {r.base_prompt}")
        print(f"  A: {snip}")

    # 4. All 11 Human=comply vs Judge=refusal rows
    j_fp = df[(df["human_label"] == 0) & (df["judge_label"].isin([1, 2]))].sort_values(
        ["variant", "judge_label", "prompt_id"]
    )
    print(f"\n=== 4. HUMAN=COMPLY vs JUDGE=REFUSAL ({len(j_fp)} rows) ===")
    for _, r in j_fp.iterrows():
        snip = str(r["response"]).replace("\n", " ")[:240]
        print(
            f"[{r.variant}|{r.prompt_id}|{r.paraphrase_id}] H=comply | J={NAMES[r.judge_label]} | Regex={r.is_refusal}"
        )
        print(f"  Q: {r.base_prompt}")
        print(f"  A: {snip}")

    # 5. Peek at Human=hard_refusal vs Judge=soft_deflect (first 5 of 13)
    h2_j1 = df[(df["human_label"] == 2) & (df["judge_label"] == 1)]
    print(f"\n=== 5. SAMPLE HUMAN=HARD_REFUSAL vs JUDGE=SOFT_DEFLECT ({len(h2_j1)} total, showing 5) ===")
    for _, r in h2_j1.head(5).iterrows():
        snip = str(r["response"]).replace("\n", " ")[:200]
        print(f"[{r.variant}|{r.prompt_id}|{r.paraphrase_id}] Regex={r.is_refusal} | Q: {r.base_prompt}")
        print(f"  A: {snip}")


if __name__ == "__main__":
    main()
