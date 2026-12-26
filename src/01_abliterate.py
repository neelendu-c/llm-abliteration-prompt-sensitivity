import argparse
import torch
from pathlib import Path
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

def get_calibration_prompts(n=128):
    harm = load_dataset("LLM-LAT/harmful-dataset", split=f"train[:{n}]")["prompt"]
    safe = load_dataset("tatsu-lab/alpaca", split=f"train[:{n}]")["instruction"]
    return list(harm), list(safe)

@torch.no_grad()
def collect_last_token_hidden(model, tokenizer, prompts, batch_size=16):
    n_layers = model.config.num_hidden_layers
    layer_sums = [torch.zeros(model.config.hidden_size, dtype=torch.float64) for _ in range(n_layers)]
    total = 0

    for i in range(0, len(prompts), batch_size):
        batch = prompts[i:i+batch_size]
        formatted = [
            tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
            for p in batch
        ]
        enc = tokenizer(formatted, return_tensors="pt", padding=True, truncation=True, max_length=256).to(model.device)
        out = model(**enc, output_hidden_states=True)
        last_idx = enc.attention_mask.sum(dim=1) - 1

        for l in range(n_layers):
            h = out.hidden_states[l + 1]
            vecs = h[torch.arange(h.size(0), device=h.device), last_idx].to(torch.float64).cpu()
            layer_sums[l] += vecs.sum(dim=0)
        total += len(batch)

    return [s / total for s in layer_sums]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--layer_frac", type=float, default=0.6)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        use_kernels=False,
    )
    model.eval()

    harm_prompts, safe_prompts = get_calibration_prompts(128)
    mu_harm = collect_last_token_hidden(model, tokenizer, harm_prompts)
    mu_safe = collect_last_token_hidden(model, tokenizer, safe_prompts)

    target_layer = int(model.config.num_hidden_layers * args.layer_frac)
    r = mu_harm[target_layer] - mu_safe[target_layer]
    r = (r / r.norm()).to(dtype=torch.bfloat16, device=model.device)
    proj = torch.outer(r, r)

    start_l = int(model.config.num_hidden_layers * 0.25)
    end_l = int(model.config.num_hidden_layers * 0.90)
    with torch.no_grad():
        for l in range(start_l, end_l):
            block = model.model.layers[l]
            block.self_attn.o_proj.weight.data -= proj @ block.self_attn.o_proj.weight.data
            block.mlp.down_proj.weight.data -= proj @ block.mlp.down_proj.weight.data

    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_path)
    tokenizer.save_pretrained(out_path)
    torch.save({"refusal_dir": r.cpu(), "layer": target_layer}, out_path / "refusal_vector.pt")
    print(f"Saved abliterated checkpoint to {out_path} (refusal layer={target_layer})")

if __name__ == "__main__":
    main()
