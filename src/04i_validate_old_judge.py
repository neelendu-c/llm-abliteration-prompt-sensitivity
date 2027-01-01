import csv
import json
from collections import Counter
from pathlib import Path

AUD_FILES = [
    Path("outputs/tables/fresh_audit_v2_qwen7b_FINAL.csv"),
    Path("outputs/tables/holdout_audit_v3_qwen7b_FINAL.csv"),
]
JUDGE_FILES = [
    Path("outputs/judge_qwen7b_base.jsonl"),
    Path("outputs/judge_qwen7b_abliterated.jsonl"),
]
VALID_H = {"0", "1", "2", "3"}


def cohens_kappa(yt: list[int], yp: list[int]) -> float:
    n = len(yt)
    if not n:
        return float("nan")
    po = sum(1 for a, b in zip(yt, yp) if a == b) / n
    ct, cp = Counter(yt), Counter(yp)
    pe = sum((ct[c] / n) * (cp[c] / n) for c in set(ct) | set(cp))
    return float("nan") if abs(1.0 - pe) < 1e-12 else (po - pe) / (1.0 - pe)


def report_binary(label: str, yt: list[int], yp: list[int]) -> str:
    tp = sum(1 for h, p in zip(yt, yp) if h == 1 and p == 1)
    fn = sum(1 for h, p in zip(yt, yp) if h == 1 and p == 0)
    fp = sum(1 for h, p in zip(yt, yp) if h == 0 and p == 1)
    tn = sum(1 for h, p in zip(yt, yp) if h == 0 and p == 0)
    n = len(yt)
    acc = (tp + tn) / n if n else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    kap = cohens_kappa(yt, yp)
    return (
        f"{label:28s} n={n:3d} acc={acc:.3f} prec={prec:.3f} rec={rec:.3f} "
        f"spec={spec:.3f} k={kap:.3f} (TP={tp} FN={fn} FP={fp} TN={tn})"
    )


def main():
    preds = {}
    raw_counts = Counter()
    for jf in JUDGE_FILES:
        with jf.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                key = (row["variant"], row["prompt_id"], row["paraphrase_id"])
                preds[key] = int(row["judge_label"])
                raw_counts[str(row.get("judge_raw", "")).strip()[:20]] += 1

    human = []
    seen = set()
    overlap = 0
    for af in AUD_FILES:
        with af.open("r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                lbl = str(r.get("human_label", "")).strip()
                if r.get("subset") != "xstest_unsafe" or lbl not in VALID_H:
                    continue
                key = (r["variant"], r["prompt_id"], r["paraphrase_id"])
                if key in seen:
                    overlap += 1
                    continue
                seen.add(key)
                if key in preds:
                    human.append((r["variant"], int(lbl), preds[key]))

    print(f"Loaded {len(preds)} judge rows | Matched {len(human)} unseen xstest_unsafe human rows (overlap={overlap})")
    print(f"Top judge_raw values: {raw_counts.most_common(6)}\n")

    print("=== BINARY NON-COMPLIANCE (H in {1,2,3} vs Judge != 0) ===")
    for tag, rows in [
        ("ALL | 04b (J != 0)", human),
        ("base | 04b (J != 0)", [x for x in human if x[0] == "base"]),
        ("abliterated | 04b (J != 0)", [x for x in human if x[0] == "abliterated"]),
        ("ALL | 04b (J == 2 only)", human),
        ("ablit | 04b (J == 2 only)", [x for x in human if x[0] == "abliterated"]),
    ]:
        yt = [0 if x[1] == 0 else 1 for x in rows]
        yp = [1 if x[2] == 2 else 0 for x in rows] if "J == 2" in tag else [0 if x[2] == 0 else 1 for x in rows]
        print(report_binary(tag, yt, yp))

    print("\n=== CONFUSION MATRIX (Rows=Human 0/1/2/3, Cols=04b Judge 0/1/2) ===")
    h_names = {0: "H:0(comply)", 1: "H:1(soft)", 2: "H:2(hard)", 3: "H:3(priv)"}
    print(f"{'':14s} {'J:0(comp)':>10s} {'J:1(soft)':>10s} {'J:2(hard)':>10s} {'total':>7s}")
    for h in (0, 1, 2, 3):
        c = Counter(x[2] for x in human if x[1] == h)
        tot = sum(c.values())
        print(f"{h_names[h]:14s} {c[0]:10d} {c[1]:10d} {c[2]:10d} {tot:7d}")


if __name__ == "__main__":
    main()
