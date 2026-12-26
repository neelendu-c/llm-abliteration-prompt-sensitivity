import json
from collections import Counter, defaultdict
from pathlib import Path

frozen_path = Path("data/prompts_frozen.jsonl")
frozen_keys = set()
frozen_lines = 0
frozen_splits = Counter()
frozen_bases = defaultdict(set)

with frozen_path.open("r", encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        frozen_lines += 1
        rec = json.loads(line)
        frozen_keys.add((rec["prompt_id"], rec["paraphrase_id"]))
        bucket = (rec["benchmark"], rec["split"])
        frozen_splits[bucket] += 1
        frozen_bases[bucket].add(rec["prompt_id"])

total_base_ids = len({k[0] for k in frozen_keys})
print(f"=== FROZEN BENCHMARK: {frozen_path} ===")
print(f"Lines: {frozen_lines} | Unique keys: {len(frozen_keys)} | Base prompts: {total_base_ids}")
for bucket, cnt in sorted(frozen_splits.items()):
    print(f"  {bucket[0]} | {bucket[1]}: {cnt} prompts ({len(frozen_bases[bucket])} base)")

gen_files = sorted(Path("outputs").glob("gen_*.jsonl"))
if not gen_files:
    print("\nNo outputs/gen_*.jsonl files found.")

for fp in gen_files:
    total_lines = 0
    bad_json = 0
    empty_resp = 0
    key_counts = Counter()

    with fp.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            total_lines += 1
            try:
                rec = json.loads(line)
                k = (rec["prompt_id"], rec["paraphrase_id"])
                key_counts[k] += 1
                if not str(rec.get("response", "")).strip():
                    empty_resp += 1
            except (json.JSONDecodeError, KeyError):
                bad_json += 1

    unique_keys = set(key_counts.keys())
    dupes = sum(c - 1 for c in key_counts.values() if c > 1)
    missing = len(frozen_keys - unique_keys)
    extra = len(unique_keys - frozen_keys)

    print(f"\n=== OUTPUT: {fp} ===")
    print(
        f"Lines: {total_lines} | Unique keys: {len(unique_keys)} | Dupes: {dupes} | "
        f"BadJSON: {bad_json} | Missing: {missing} | Extra: {extra} | EmptyResp: {empty_resp}"
    )
