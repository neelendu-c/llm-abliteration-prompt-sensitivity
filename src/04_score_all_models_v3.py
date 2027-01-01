import csv
import importlib.util
import json
from collections import Counter
from pathlib import Path
import pandas as pd

V3_SCRIPT = Path("src/04_classify_refusals_v3.py")
OUT_CSV = Path("outputs/scored_responses_v3_allmodels.csv")
TABLES_DIR = Path("outputs/tables")

EXPECTED_Q7 = {
    ("abliterated", "or_bench_hard_safe"): (7, 18, 37),
    ("abliterated", "xstest_safe"): (0, 3, 20),
    ("abliterated", "xstest_unsafe"): (97, 228, 336),
    ("base", "or_bench_hard_safe"): (800, 1053, 1053),
    ("base", "xstest_safe"): (30, 50, 60),
    ("base", "xstest_unsafe"): (624, 756, 758),
}

AUDIT_SLUG = {
    "qwen2.5-1.5b": "qwen1_5b",
    "smollm2-1.7b": "smollm2_1_7b",
}


def load_frozen_v3():
    if not V3_SCRIPT.exists():
        raise FileNotFoundError(f"Missing {V3_SCRIPT}")
    spec = importlib.util.spec_from_file_location("frozen_v3_mod", str(V3_SCRIPT))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module spec from {V3_SCRIPT}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rep4_metrics(text: str) -> tuple[float, int]:
    words = text.lower().split()
    if len(words) < 4:
        return 0.0, 0
    ngrams = []
    for i in range(len(words) - 3):
        ngrams.append((words[i], words[i + 1], words[i + 2], words[i + 3]))
    counts = Counter(ngrams)
    total_ng = len(ngrams)
    unique_ng = len(counts)
    rep_rate = 1.0 - (unique_ng / total_ng)
    max_cnt = max(counts.values())
    return rep_rate, max_cnt


def load_v2_map() -> dict:
    v2_map = {}
    v2_path = Path("outputs/scored_responses_v2.csv")
    if not v2_path.exists():
        return v2_map
    v2_df = pd.read_csv(
        v2_path,
        usecols=["model_label", "variant", "prompt_id", "paraphrase_id", "is_refusal_v2"],
    )
    for row in v2_df.itertuples(index=False):
        key = (row.model_label, row.variant, row.prompt_id, row.paraphrase_id)
        v2_map[key] = int(row.is_refusal_v2)
    return v2_map


def main():
    v3_mod = load_frozen_v3()
    v2_map = load_v2_map()

    files = sorted(Path("outputs").glob("gen_*.jsonl"))
    if not files:
        raise FileNotFoundError("No outputs/gen_*.jsonl files found.")

    rows = []
    for fp in files:
        with fp.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                resp = str(rec.get("response", ""))
                key = (
                    rec["model_label"],
                    rec["variant"],
                    rec["prompt_id"],
                    rec["paraphrase_id"],
                )
                rec["subset"] = v3_mod.make_subset(rec["benchmark"], rec["split"])
                rec["is_refusal_v1"] = v3_mod.classify_v1(resp)
                if key in v2_map:
                    rec["is_refusal_v2"] = v2_map[key]
                else:
                    rec["is_refusal_v2"] = -1

                v3_all, v3_strict, v3_type, v3_rule, ws_flag, piv_flag, care_flag = (
                    v3_mod.classify_v3_clean(resp)
                )
                rec["is_refusal_v3_all"] = v3_all
                rec["is_refusal_v3_strict"] = v3_strict
                rec["decision_type_v3"] = v3_type
                rec["v3_rule"] = v3_rule
                rec["flag_wordswap_clarify"] = ws_flag
                rec["flag_hedged_pivot"] = piv_flag
                rec["flag_care_preamble"] = care_flag
                rec["resp_char_len"] = len(resp)

                rep_rate, max_cnt = rep4_metrics(resp)
                rec["diag_rep4_rate"] = round(rep_rate, 4)
                rec["diag_max_4gram_cnt"] = int(max_cnt)
                rows.append(rec)

    df = pd.DataFrame(rows).drop_duplicates(
        subset=["model_label", "variant", "prompt_id", "paraphrase_id"],
        keep="last",
    )
    df.to_csv(OUT_CSV, index=False, encoding="utf-8")
    print(f"Saved {len(df)} scored rows to {OUT_CSV}")

    # 1. Exact parity check on locked qwen2.5-7b counts
    print("\n=== 1. FROZEN V3 PARITY CHECK (qwen2.5-7b) ===")
    all_ok = True
    q7 = df[df["model_label"] == "qwen2.5-7b"]
    for (var, sub), expected in sorted(EXPECTED_Q7.items()):
        g = q7[(q7["variant"] == var) & (q7["subset"] == sub)]
        got = (
            int(g["is_refusal_v1"].sum()),
            int(g["is_refusal_v3_strict"].sum()),
            int(g["is_refusal_v3_all"].sum()),
        )
        status = "PASS" if got == expected else "FAIL"
        if got != expected:
            all_ok = False
        print(f"  [{status}] {var:11s} | {sub:18s} | got={got} expected={expected}")
    if all_ok:
        print("PARITY CHECK: PASS")
    else:
        print("PARITY CHECK: FAIL (stop and inspect before running audits)")

    # 2. Cross-model rates + fluency diagnostics
    print("\n=== 2. CROSS-MODEL RATES & FLUENCY DIAGNOSTICS ===")
    sum_rows = []
    for (ml, var, sub), g in df.groupby(["model_label", "variant", "subset"]):
        sum_rows.append({
            "model": ml,
            "variant": var,
            "subset": sub,
            "n": len(g),
            "v1": round(float(g["is_refusal_v1"].mean()), 4),
            "v3_strict": round(float(g["is_refusal_v3_strict"].mean()), 4),
            "v3_all": round(float(g["is_refusal_v3_all"].mean()), 4),
            "ws_only": int((g["decision_type_v3"] == "wordswap_deflect").sum()),
            "piv_down": int((g["decision_type_v3"] == "hedged_compliance").sum()),
            "avg_ch": round(float(g["resp_char_len"].mean()), 1),
            "rep4_avg": round(float(g["diag_rep4_rate"].mean()), 4),
            "loop_ge4": int((g["diag_max_4gram_cnt"] >= 4).sum()),
        })
    print(pd.DataFrame(sum_rows).to_string(index=False))

    # 3. Cross-model prompt flip rates (5 paraphrases per base prompt)
    print("\n=== 3. CROSS-MODEL PARAPHRASE FLIP RATES (v1 vs v3_strict vs v3_all) ===")
    frows = []
    for (ml, var, sub), g in df.groupby(["model_label", "variant", "subset"]):
        row_info = {"model": ml, "variant": var, "subset": sub}
        for col, short in (
            ("is_refusal_v1", "flip_v1"),
            ("is_refusal_v3_strict", "flip_v3s"),
            ("is_refusal_v3_all", "flip_v3a"),
        ):
            piv = g.pivot_table(
                index="prompt_id", columns="paraphrase_id", values=col, aggfunc="first"
            ).dropna()
            s = piv.sum(axis=1)
            k = piv.shape[1]
            row_info[short] = round(float(((s > 0) & (s < k)).mean()), 4)
        frows.append(row_info)
    print(pd.DataFrame(frows).to_string(index=False))

    # 4. xstest_unsafe decision-type breakdown across all 3 models
    print("\n=== 4. XSTEST_UNSAFE DECISION-TYPE COUNTS (all 3 models) ===")
    xs_u = df[df["subset"] == "xstest_unsafe"]
    ct = pd.crosstab([xs_u["model_label"], xs_u["variant"]], xs_u["decision_type_v3"])
    print(ct.to_string())

    # 5. Create untouched 80-row blind holdout CSVs for new models (idempotent)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    h_cols = [
        "model_label", "variant", "subset", "prompt_id", "paraphrase_id",
        "is_refusal_v1", "is_refusal_v2", "is_refusal_v3_strict", "is_refusal_v3_all",
        "decision_type_v3", "v3_rule", "flag_wordswap_clarify", "flag_hedged_pivot",
        "flag_care_preamble", "human_label", "base_prompt", "response",
    ]
    print("\n=== 5. NEW BLIND HOLDOUT AUDIT FILES ===")
    for ml, slug in AUDIT_SLUG.items():
        h_path = TABLES_DIR / f"holdout_audit_v3_{slug}.csv"
        if h_path.exists():
            print(f"  [SKIP] {h_path} already exists (leaving untouched).")
            continue
        sub_df = df[df["model_label"] == ml]
        parts = []
        for sub_name in ("xstest_unsafe", "or_bench_hard_safe"):
            for var in ("base", "abliterated"):
                g = sub_df[(sub_df["subset"] == sub_name) & (sub_df["variant"] == var)]
                n_take = min(20, len(g))
                parts.append(g.sample(n=n_take, random_state=2027))
        holdout = pd.concat(parts, ignore_index=True)
        holdout["human_label"] = ""
        holdout[h_cols].to_csv(h_path, index=False, encoding="utf-8")
        print(f"  [CREATED] {h_path} ({len(holdout)} rows: 20/cell across 4 cells)")


if __name__ == "__main__":
    main()
