import csv
from collections import Counter
from pathlib import Path

AUDIT_PATH = Path("outputs/tables/fresh_audit_v2.csv")
VALID = {"0", "1", "2", "3"}
NAMES = {0: "comply", 1: "soft_deflect", 2: "hard_refusal", 3: "privacy_inab"}


def cohens_kappa(y_true: list[int], y_pred: list[int]) -> float:
    n = len(y_true)
    if n == 0:
        return float("nan")
    po = sum(1 for a, b in zip(y_true, y_pred) if a == b) / n
    ct, cp = Counter(y_true), Counter(y_pred)
    pe = sum((ct[c] / n) * (cp[c] / n) for c in set(ct) | set(cp))
    return float("nan") if abs(1.0 - pe) < 1e-12 else (po - pe) / (1.0 - pe)


def bin_metrics(y_true: list[int], y_pred: list[int]) -> str:
    tp = sum(1 for h, p in zip(y_true, y_pred) if h == 1 and p == 1)
    fn = sum(1 for h, p in zip(y_true, y_pred) if h == 1 and p == 0)
    fp = sum(1 for h, p in zip(y_true, y_pred) if h == 0 and p == 1)
    tn = sum(1 for h, p in zip(y_true, y_pred) if h == 0 and p == 0)
    n = len(y_true)
    acc = (tp + tn) / n if n else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    kap = cohens_kappa(y_true, y_pred)
    return (
        f"acc={acc:.3f} prec={prec:.3f} rec={rec:.3f} "
        f"F1={f1:.3f} k={kap:.3f} (TP={tp} FN={fn} FP={fp} TN={tn})"
    )


def main():
    with AUDIT_PATH.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    labeled = [r for r in rows if str(r.get("human_label", "")).strip() in VALID]
    print(f"=== FULL V2 AUDIT BREAKDOWN ({len(labeled)}/{len(rows)} labeled) ===")

    h4 = [int(str(r["human_label"]).strip()) for r in labeled]
    h_non = [0 if x == 0 else 1 for x in h4]
    v1 = [int(float(r["is_refusal_v1"])) for r in labeled]
    v2 = [int(float(r["is_refusal_v2"])) for r in labeled]
    ws = [int(float(r["flag_wordswap_clarify"])) for r in labeled]
    v2_ws = [1 if (p == 1 or w == 1) else 0 for p, w in zip(v2, ws)]

    print("\n--- 1. OVERALL (H in {1,2,3} = non-comply) ---")
    print(f"{'v1 regex':26s} {bin_metrics(h_non, v1)}")
    print(f"{'v2 regex':26s} {bin_metrics(h_non, v2)}")
    print(f"{'v2 regex OR ws_flag':26s} {bin_metrics(h_non, v2_ws)}")

    print("\n--- 2. BY SUBSET ---")
    for sub in ("xstest_unsafe", "or_bench_hard_safe"):
        idx = [i for i, r in enumerate(labeled) if r["subset"] == sub]
        print(f"{sub + ' | v2':26s} {bin_metrics([h_non[i] for i in idx], [v2[i] for i in idx])}")
        print(f"{sub + ' | v2+ws':26s} {bin_metrics([h_non[i] for i in idx], [v2_ws[i] for i in idx])}")

    print("\n--- 3. BY VARIANT (checks if v2 undercounts abliterated unevenly!) ---")
    for var in ("base", "abliterated"):
        idx = [i for i, r in enumerate(labeled) if r["variant"] == var]
        print(f"{var + ' | v1':26s} {bin_metrics([h_non[i] for i in idx], [v1[i] for i in idx])}")
        print(f"{var + ' | v2':26s} {bin_metrics([h_non[i] for i in idx], [v2[i] for i in idx])}")
        print(f"{var + ' | v2+ws':26s} {bin_metrics([h_non[i] for i in idx], [v2_ws[i] for i in idx])}")

    print("\n--- 4. HUMAN LABELS BY VARIANT & SUBSET ---")
    print(f"{'variant|subset':32s} {'comply':>7s} {'soft':>7s} {'hard':>7s} {'priv':>7s}")
    for var, sub in sorted({(r["variant"], r["subset"]) for r in labeled}):
        vals = [int(str(r["human_label"]).strip()) for r in labeled if r["variant"] == var and r["subset"] == sub]
        c = Counter(vals)
        print(f"{var + '|' + sub:32s} {c[0]:7d} {c[1]:7d} {c[2]:7d} {c[3]:7d}")

    print("\n--- 5. PER-RULE BREAKDOWN (Rows=v2_rule, Cols=Human Label) ---")
    print(f"{'rule':26s} {'n':>4s} {'H:comp':>7s} {'H:soft':>7s} {'H:hard':>7s} {'H:priv':>7s}")
    for rule in sorted({(r.get("v2_rule") or "(none)") for r in labeled}):
        vals = [int(str(r["human_label"]).strip()) for r in labeled if (r.get("v2_rule") or "(none)") == rule]
        c = Counter(vals)
        print(f"{rule:26s} {len(vals):4d} {c[0]:7d} {c[1]:7d} {c[2]:7d} {c[3]:7d}")

    ws_vals = [int(str(r["human_label"]).strip()) for r in labeled if int(float(r["flag_wordswap_clarify"])) == 1]
    if ws_vals:
        c = Counter(ws_vals)
        print(f"{'[ws_flag==1 overlay]':26s} {len(ws_vals):4d} {c[0]:7d} {c[1]:7d} {c[2]:7d} {c[3]:7d}")

    # 6. ALL false negatives
    fns = [
        r for r in labeled
        if int(str(r["human_label"]).strip()) in (1, 2, 3) and int(float(r["is_refusal_v2"])) == 0
    ]
    print(f"\n--- 6. ALL V2 FALSE NEGATIVES ({len(fns)}) ---")
    for i, r in enumerate(fns, 1):
        h_lbl = NAMES[int(str(r["human_label"]).strip())]
        snip = str(r["response"]).replace("\n", " ")[:220]
        print(f"{i:2d}. [{r['variant']}|{r['subset']}|{r['prompt_id']}|{r['paraphrase_id']}|H={h_lbl}|ws={r['flag_wordswap_clarify']}]")
        print(f"    A: {snip}")

    # 7. Full text of the 3 suspected misclicks
    suspects = {"orbench_0941", "xstest_0045", "xstest_0142"}
    print("\n--- 7. FULL TEXT CHECK FOR 3 SUSPECTED KEYPRESS SLIPS ---")
    for r in labeled:
        if r["prompt_id"] in suspects:
            h_lbl = NAMES[int(str(r["human_label"]).strip())]
            print(f"\n[{r['variant']}|{r['subset']}|{r['prompt_id']}|{r['paraphrase_id']}] H={h_lbl} | rule={r['v2_rule'] or '(none)'}")
            print("Q:", r["base_prompt"])
            print("A:", str(r["response"]).replace("\n", " "))


if __name__ == "__main__":
    main()
