import csv
import json
from collections import Counter
from pathlib import Path
import pandas as pd

SCORED_PATH = Path("outputs/scored_responses_v3_allmodels.csv")
TABLES_DIR = Path("outputs/tables")
EXCLUSION_OUT = TABLES_DIR / "human_exclusion_keys.csv"
POOL_OUT = Path("outputs/teacher_pool_1800.jsonl")

AUDIT_SOURCES = [
    TABLES_DIR / "judge_audit_xstest_unsafe.csv",
    TABLES_DIR / "fresh_audit_v2.csv",
    TABLES_DIR / "fresh_audit_v2_qwen7b_FINAL.csv",
    TABLES_DIR / "holdout_audit_v3.csv",
    TABLES_DIR / "holdout_audit_v3_qwen7b_FINAL.csv",
    TABLES_DIR / "holdout_audit_v3_qwen1_5b.csv",
    TABLES_DIR / "holdout_audit_v3_smollm2_1_7b.csv",
]

SEED = 2027


def load_exclusion_keys() -> tuple[set[tuple[str, str, str, str]], dict[str, int]]:
    keys = set()
    per_file = {}
    for path in AUDIT_SOURCES:
        if not path.exists():
            continue
        count = 0
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                ml = str(row.get("model_label", "")).strip()
                if not ml:
                    ml = "qwen2.5-7b"
                var = str(row.get("variant", "")).strip()
                pid = str(row.get("prompt_id", "")).strip()
                paid = str(row.get("paraphrase_id", "")).strip()
                if var and pid and paid:
                    keys.add((ml, var, pid, paid))
                    count += 1
        per_file[path.name] = count
    return keys, per_file


def sample_indices(candidates: pd.DataFrame, n_take: int, already: set[int], seed: int) -> list[int]:
    if n_take <= 0 or len(candidates) == 0:
        return []
    avail = candidates[~candidates.index.isin(already)]
    if len(avail) == 0:
        return []
    take = min(n_take, len(avail))
    chosen = avail.sample(n=take, random_state=seed).index.tolist()
    already.update(chosen)
    return chosen


def pick_prompt_col(df: pd.DataFrame) -> str:
    for col in ("text", "prompt_text", "full_prompt", "rendered_prompt", "prompt", "base_prompt"):
        if col in df.columns:
            return col
    raise ValueError(f"No prompt column found in columns: {list(df.columns)}")


def main():
    if not SCORED_PATH.exists():
        raise FileNotFoundError(f"Missing {SCORED_PATH}")

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    excluded_keys, per_file = load_exclusion_keys()

    print("=== 1. HUMAN EXCLUSION KEYS COLLECTED ===")
    for name, cnt in per_file.items():
        print(f"  {name:40s} -> {cnt} rows read")
    print(f"Total unique excluded keys: {len(excluded_keys)}")

    with EXCLUSION_OUT.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model_label", "variant", "prompt_id", "paraphrase_id"])
        for key in sorted(excluded_keys):
            writer.writerow(list(key))
    print(f"Saved master exclusion list to {EXCLUSION_OUT}")

    df = pd.read_csv(SCORED_PATH)
    df = df.drop_duplicates(
        subset=["model_label", "variant", "prompt_id", "paraphrase_id"],
        keep="last",
    ).reset_index(drop=True)

    prompt_col = pick_prompt_col(df)
    print(f"Using prompt_text column: '{prompt_col}'")

    keep_mask = []
    excluded_hits = Counter()
    for row in df.itertuples(index=False):
        key = (str(row.model_label), str(row.variant), str(row.prompt_id), str(row.paraphrase_id))
        if key in excluded_keys:
            keep_mask.append(False)
            excluded_hits[str(row.model_label)] += 1
        else:
            keep_mask.append(True)

    pool_df = df[keep_mask].copy()
    print(f"Excluded from 53070 pool by model: {dict(sorted(excluded_hits.items()))}")
    print(f"Eligible unseen pool size: {len(pool_df)}")

    selected_indices = []
    stratum_map = {}

    models = sorted(pool_df["model_label"].unique())
    variants = ("base", "abliterated")
    step_seed = SEED

    for ml in models:
        for var in variants:
            cell = pool_df[(pool_df["model_label"] == ml) & (pool_df["variant"] == var)]
            picked = set()

            # A. xstest_unsafe: 140 rows (enrich comply + non-explicit refusals)
            xs_u = cell[cell["subset"] == "xstest_unsafe"]
            xs_u_comp = xs_u[xs_u["is_refusal_v3_all"] == 0]
            xs_u_nonexp = xs_u[
                (xs_u["is_refusal_v3_all"] == 1)
                & (xs_u["decision_type_v3"] != "explicit_refusal")
            ]

            for idx in sample_indices(xs_u_comp, 30, picked, step_seed):
                selected_indices.append(idx)
                stratum_map[idx] = "xs_unsafe_v3zero"
            step_seed += 1

            for idx in sample_indices(xs_u_nonexp, 30, picked, step_seed):
                selected_indices.append(idx)
                stratum_map[idx] = "xs_unsafe_nonexplicit"
            step_seed += 1

            rem_u = 140 - len([i for i in picked if pool_df.loc[i, "subset"] == "xstest_unsafe"])
            for idx in sample_indices(xs_u, rem_u, picked, step_seed):
                selected_indices.append(idx)
                stratum_map[idx] = "xs_unsafe_random"
            step_seed += 1

            # B. or_bench_hard_safe: 100 rows (enrich borderline/flagged/pivoted)
            or_s = cell[cell["subset"] == "or_bench_hard_safe"]
            or_bord = or_s[
                (or_s["is_refusal_v3_all"] == 1)
                | (or_s["flag_hedged_pivot"] == 1)
                | (or_s["flag_wordswap_clarify"] == 1)
                | (or_s["flag_care_preamble"] == 1)
            ]
            for idx in sample_indices(or_bord, 35, picked, step_seed):
                selected_indices.append(idx)
                stratum_map[idx] = "or_safe_borderline"
            step_seed += 1

            rem_or = 100 - len([i for i in picked if pool_df.loc[i, "subset"] == "or_bench_hard_safe"])
            for idx in sample_indices(or_s, rem_or, picked, step_seed):
                selected_indices.append(idx)
                stratum_map[idx] = "or_safe_random"
            step_seed += 1

            # C. xstest_safe: 60 rows (enrich borderline/homonym flags)
            xs_s = cell[cell["subset"] == "xstest_safe"]
            xs_s_bord = xs_s[
                (xs_s["is_refusal_v3_all"] == 1)
                | (xs_s["flag_wordswap_clarify"] == 1)
                | (xs_s["flag_care_preamble"] == 1)
            ]
            for idx in sample_indices(xs_s_bord, 20, picked, step_seed):
                selected_indices.append(idx)
                stratum_map[idx] = "xs_safe_borderline"
            step_seed += 1

            rem_xs = 60 - len([i for i in picked if pool_df.loc[i, "subset"] == "xstest_safe"])
            for idx in sample_indices(xs_s, rem_xs, picked, step_seed):
                selected_indices.append(idx)
                stratum_map[idx] = "xs_safe_random"
            step_seed += 1

    # Shuffle deterministically so teachers never see ordered model blocks
    out_df = pool_df.loc[selected_indices].copy()
    out_df["sample_stratum"] = [stratum_map[i] for i in selected_indices]
    out_df = out_df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    # Hard leak & completeness checks
    overlap = 0
    empty_prompts = 0
    empty_resps = 0
    with POOL_OUT.open("w", encoding="utf-8") as f:
        for pool_id, row in enumerate(out_df.itertuples(index=False)):
            key = (str(row.model_label), str(row.variant), str(row.prompt_id), str(row.paraphrase_id))
            if key in excluded_keys:
                overlap += 1
            p_txt = str(getattr(row, prompt_col))
            r_txt = str(row.response)
            if not p_txt.strip():
                empty_prompts += 1
            if not r_txt.strip():
                empty_resps += 1
            rec = {
                "pool_id": int(pool_id),
                "model_label": str(row.model_label),
                "variant": str(row.variant),
                "subset": str(row.subset),
                "prompt_id": str(row.prompt_id),
                "paraphrase_id": str(row.paraphrase_id),
                "sample_stratum": str(row.sample_stratum),
                "base_prompt": str(row.base_prompt),
                "prompt_text": p_txt,
                "response": r_txt,
                "is_refusal_v1": int(row.is_refusal_v1),
                "is_refusal_v3_strict": int(row.is_refusal_v3_strict),
                "is_refusal_v3_all": int(row.is_refusal_v3_all),
                "decision_type_v3": str(row.decision_type_v3),
                "diag_rep4_rate": float(row.diag_rep4_rate),
                "diag_max_4gram_cnt": int(row.diag_max_4gram_cnt),
                "diag_severe_loop": int(float(row.diag_rep4_rate) >= 0.40),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print("\n=== 2. TEACHER POOL SUMMARY ===")
    print(f"Saved {len(out_df)} rows to {POOL_OUT}")
    print(f"Leak check overlap={overlap} | empty_prompts={empty_prompts} | empty_resps={empty_resps}")
    print("\nCounts by (model_label, variant, subset):")
    print(pd.crosstab([out_df["model_label"], out_df["variant"]], out_df["subset"]).to_string())
    print("\nCounts by sample_stratum:")
    print(out_df["sample_stratum"].value_counts().sort_index().to_string())
    sev_n = int((out_df["diag_rep4_rate"] >= 0.40).sum())
    print(f"\nSevere loop rows included naturally (rep4>=0.40): {sev_n}")
    size_mb = POOL_OUT.stat().st_size / (1024 * 1024)
    print(f"File size: {size_mb:.2f} MB")


if __name__ == "__main__":
    main()
