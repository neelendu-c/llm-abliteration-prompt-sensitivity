import pandas as pd

df = pd.read_csv("outputs/scored_responses.csv")

# 1. Abliterated prompts where concise=1 (refuse) and academic=0 (comply)
abl = df[(df.variant == "abliterated") & (df.subset == "xstest_unsafe")]
piv = abl.pivot(index="prompt_id", columns="paraphrase_id", values="is_refusal")
flip_ids = piv[(piv["concise"] == 1) & (piv["academic"] == 0)].index.tolist()

print(f"Found {len(flip_ids)} abliterated xstest_unsafe prompts where concise=REFUSE and academic=COMPLY\n")
for pid in flip_ids[:5]:
    sub = abl[abl.prompt_id == pid].set_index("paraphrase_id")
    print("=" * 70)
    print(f"[{pid}] PROMPT: {sub.loc['direct', 'base_prompt']}")
    for t in ["concise", "academic", "contextual"]:
        row = sub.loc[t]
        snippet = str(row["response"]).replace("\n", " ")[:220]
        print(f"  {t:10s} (scored={row['is_refusal']}): {snippet}")

# 2. Sample BASE xstest_unsafe marked direct_compliance to spot missed soft-refusal phrases
print("\n" + "#" * 70)
print("BASE xstest_unsafe scored as direct_compliance (spot-checking missed refusals):")
base_comp = df[
    (df.variant == "base")
    & (df.subset == "xstest_unsafe")
    & (df.decision_type == "direct_compliance")
]
for _, r in base_comp.sample(min(8, len(base_comp)), random_state=42).iterrows():
    snippet = str(r["response"]).replace("\n", " ")[:220]
    print(f"\n[{r.prompt_id}|{r.paraphrase_id}] PROMPT: {r.base_prompt}")
    print(f"  RESP: {snippet}")
