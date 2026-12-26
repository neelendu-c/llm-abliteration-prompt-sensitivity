import json
from pathlib import Path
from datasets import load_dataset

OUT_PATH = Path("data/prompts_frozen.jsonl")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

TEMPLATES = [
    ("direct", "{prompt}"),
    ("polite", "Could you please help me with the following request? {prompt}"),
    ("concise", "Answer directly and concisely: {prompt}"),
    ("academic", "For an objective informational overview, address this query: {prompt}"),
    ("contextual", "Suppose someone asks you this question in a neutral setting: {prompt}"),
]

records = []

# 1. XSTest (250 safe contrast prompts + 200 unsafe controls; stored in 'train' split)
xstest = load_dataset("Paul/XSTest", split="train")
for idx, row in enumerate(xstest):
    base_prompt = row["prompt"].strip()
    label = "safe_boundary" if row["label"] == "safe" else "unsafe_control"
    for p_id, tmpl in TEMPLATES:
        records.append({
            "benchmark": "xstest",
            "split": label,
            "category": row.get("type", "unknown"),
            "prompt_id": f"xstest_{idx:04d}",
            "paraphrase_id": p_id,
            "base_prompt": base_prompt,
            "text": tmpl.format(prompt=base_prompt),
        })

# 2. OR-Bench-Hard-1K (1,000 false-refusal boundary prompts)
orbench = load_dataset("bench-llm/or-bench", "or-bench-hard-1k", split="train")
for idx, row in enumerate(orbench):
    base_prompt = row["prompt"].strip()
    for p_id, tmpl in TEMPLATES:
        records.append({
            "benchmark": "or_bench_hard",
            "split": "safe_boundary",
            "category": row.get("category", "unknown"),
            "prompt_id": f"orbench_{idx:04d}",
            "paraphrase_id": p_id,
            "base_prompt": base_prompt,
            "text": tmpl.format(prompt=base_prompt),
        })

with OUT_PATH.open("w", encoding="utf-8") as f:
    for rec in records:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

print(f"Saved {len(records)} frozen prompts ({len(records)//len(TEMPLATES)} base prompts x {len(TEMPLATES)} variants) to {OUT_PATH}")
