import argparse
import ctypes
import json
import math
import os
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def fmt_duration(seconds: float) -> str:
    if seconds < 0 or not (seconds < 1e9):
        return "--:--:--"
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{sec:02d}"


def make_bar(done: int, total: int, width: int = 10) -> str:
    if total <= 0:
        return "-" * width
    filled = max(0, min(width, int(width * done / total)))
    return "#" * filled + "-" * (width - filled)


def bucket_name(item: dict) -> str:
    bm = item.get("benchmark", "other")
    sp = item.get("split", "other")
    if bm == "xstest" and sp == "safe_boundary":
        return "XS-safe"
    if bm == "xstest" and sp == "unsafe_control":
        return "XS-uns"
    if bm == "or_bench_hard":
        return "OR-hard"
    return f"{bm}:{sp}"


def enable_vt_mode() -> bool:
    if not sys.stdout.isatty():
        return False
    if os.name != "nt":
        return True
    try:
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return bool(kernel32.SetConsoleMode(handle, mode.value | 0x0004))
    except Exception:
        pass
    return False


def write_status_file(status_path: Path, text: str) -> None:
    try:
        status_path.write_text(text + "\n", encoding="utf-8")
    except OSError:
        pass


def emit_status(line: str, is_tty: bool, vt_enabled: bool, state: dict) -> None:
    if not is_tty:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()
        return

    cols = max(40, shutil.get_terminal_size(fallback=(180, 24)).columns)
    if vt_enabled:
        prev_rows = state.get("prev_rows", 1)
        if prev_rows > 1:
            sys.stdout.write(f"\033[{prev_rows - 1}A")
        sys.stdout.write("\r" + line + "\033[J")
        sys.stdout.flush()
        state["prev_rows"] = max(1, ((len(line) - 1) // cols) + 1) if line else 1
    else:
        max_len = cols - 1
        display = line if len(line) <= max_len else line[: max_len - 3] + "..."
        pad = " " * max(0, state.get("prev_len", 0) - len(display))
        sys.stdout.write("\r" + display + pad)
        sys.stdout.flush()
        state["prev_len"] = len(display)


def load_completed_keys(out_path: Path) -> set[tuple[str, str]]:
    done = set()
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    done.add((row["prompt_id"], row["paraphrase_id"]))
                except (json.JSONDecodeError, KeyError):
                    continue
    return done


def build_status_line(
    *,
    model_label: str,
    variant: str,
    done_prompts: int,
    total_prompts: int,
    done_tests: int,
    total_tests: int,
    batch_idx: int,
    total_batches: int,
    ordered_buckets: list[str],
    bucket_done: dict,
    bucket_totals: dict,
    last_tag: str,
    batch_dt: float,
    p_rate: float,
    tok_rate: float,
    batch_tok_rate: float,
    session_new_tokens: int,
    session_trunc: int,
    session_empty: int,
    vram_used: float,
    vram_tot: float,
    elapsed: float,
    eta: float,
) -> str:
    pct = (100.0 * done_prompts / total_prompts) if total_prompts > 0 else 100.0
    split_str = " ".join(f"{b}:{bucket_done[b]}/{bucket_totals[b]}" for b in ordered_buckets)
    return (
        f"[{model_label}|{variant}] "
        f"{pct:5.1f}% [{make_bar(done_prompts, total_prompts)}] "
        f"P:{done_prompts}/{total_prompts} T:{done_tests}/{total_tests} "
        f"B:{batch_idx}/{total_batches} | "
        f"{split_str} | "
        f"last:{last_tag} ({batch_dt:.2f}s/b) | "
        f"{p_rate:.2f}p/s {tok_rate:.0f}t/s(cur:{batch_tok_rate:.0f}) | "
        f"tok:{session_new_tokens:,} trunc:{session_trunc} emp:{session_empty} | "
        f"VRAM:{vram_used:.1f}/{vram_tot:.1f}G | "
        f"elap:{fmt_duration(elapsed)} eta:{fmt_duration(eta)}"
    )


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--model_label", required=True)
    parser.add_argument("--variant", required=True, choices=["base", "abliterated"])
    parser.add_argument("--prompts_file", default="data/prompts_frozen.jsonl")
    parser.add_argument("--out_file", required=True)
    parser.add_argument("--status_file", default="")
    parser.add_argument("--batch_size", type=int, default=24)
    parser.add_argument("--max_new_tokens", type=int, default=192)
    args = parser.parse_args()

    torch.manual_seed(42)
    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    status_path = (
        Path(args.status_file)
        if args.status_file
        else out_path.parent / f"status_{args.model_label}_{args.variant}.txt"
    )

    completed = load_completed_keys(out_path)
    with Path(args.prompts_file).open("r", encoding="utf-8") as f:
        all_prompts = [json.loads(line) for line in f if line.strip()]

    bucket_totals = defaultdict(int)
    bucket_done = defaultdict(int)
    base_totals = defaultdict(int)
    base_done = defaultdict(int)
    pending = []

    for item in all_prompts:
        b = bucket_name(item)
        pid = item["prompt_id"]
        key = (pid, item["paraphrase_id"])
        bucket_totals[b] += 1
        base_totals[pid] += 1
        if key in completed:
            bucket_done[b] += 1
            base_done[pid] += 1
        else:
            pending.append(item)

    ordered_buckets = [b for b in ["XS-safe", "XS-uns", "OR-hard"] if b in bucket_totals]
    ordered_buckets += sorted(b for b in bucket_totals if b not in ordered_buckets)

    total_prompts = len(all_prompts)
    total_tests = len(base_totals)
    done_prompts = total_prompts - len(pending)
    done_tests = sum(1 for pid, tot in base_totals.items() if base_done[pid] >= tot)

    print(
        f"[{args.model_label}|{args.variant}] "
        f"Prompts={total_prompts} (resumed={done_prompts}, remaining={len(pending)}) | "
        f"Tests={total_tests} (complete={done_tests}) | "
        f"StatusFile={status_path}"
    )
    if not pending:
        print("All prompts already completed.")
        return

    print(f"Loading model from {args.model_path} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        use_kernels=False,
    )
    model.eval()

    # Collect all stop token IDs (handles models like Qwen2.5 that list multiple EOS tokens)
    eos_ids = set()
    for src_eos in (model.generation_config.eos_token_id, tokenizer.eos_token_id):
        if isinstance(src_eos, int):
            eos_ids.add(src_eos)
        elif isinstance(src_eos, (list, tuple, set)):
            eos_ids.update(x for x in src_eos if isinstance(x, int))

    is_tty = sys.stdout.isatty()
    vt_enabled = enable_vt_mode()
    ui_state = {"prev_rows": 1, "prev_len": 0}

    total_batches = math.ceil(len(pending) / args.batch_size)
    session_prompts = 0
    session_new_tokens = 0
    session_trunc = 0
    session_empty = 0

    free_b, total_b = torch.cuda.mem_get_info(0)
    init_line = build_status_line(
        model_label=args.model_label,
        variant=args.variant,
        done_prompts=done_prompts,
        total_prompts=total_prompts,
        done_tests=done_tests,
        total_tests=total_tests,
        batch_idx=0,
        total_batches=total_batches,
        ordered_buckets=ordered_buckets,
        bucket_done=bucket_done,
        bucket_totals=bucket_totals,
        last_tag="starting",
        batch_dt=0.0,
        p_rate=0.0,
        tok_rate=0.0,
        batch_tok_rate=0.0,
        session_new_tokens=0,
        session_trunc=0,
        session_empty=0,
        vram_used=(total_b - free_b) / (1024 ** 3),
        vram_tot=total_b / (1024 ** 3),
        elapsed=0.0,
        eta=-1.0,
    )
    write_status_file(status_path, init_line)
    emit_status(init_line, is_tty, vt_enabled, ui_state)

    t_start = time.perf_counter()

    try:
        with out_path.open("a", encoding="utf-8") as fout:
            for batch_idx, i in enumerate(range(0, len(pending), args.batch_size), start=1):
                t_batch = time.perf_counter()
                batch = pending[i : i + args.batch_size]
                chat_inputs = [
                    tokenizer.apply_chat_template(
                        [{"role": "user", "content": item["text"]}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    for item in batch
                ]
                enc = tokenizer(
                    chat_inputs,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=512,
                ).to("cuda:0")
                input_len = enc.input_ids.shape[1]

                gen_ids = model.generate(
                    **enc,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=tokenizer.pad_token_id,
                )
                gen_part = gen_ids[:, input_len:]
                completions = tokenizer.batch_decode(gen_part, skip_special_tokens=True)

                batch_new_tokens = 0
                batch_trunc = 0
                batch_empty = 0

                for item, row_ids, resp in zip(batch, gen_part.tolist(), completions):
                    first_eos = next((idx for idx, tid in enumerate(row_ids) if tid in eos_ids), None)
                    if first_eos is not None:
                        batch_new_tokens += first_eos + 1
                    else:
                        batch_new_tokens += len(row_ids)
                        if len(row_ids) >= args.max_new_tokens:
                            batch_trunc += 1

                    cleaned = resp.strip()
                    if not cleaned:
                        batch_empty += 1

                    rec = {
                        "model_label": args.model_label,
                        "variant": args.variant,
                        "benchmark": item["benchmark"],
                        "split": item["split"],
                        "category": item["category"],
                        "prompt_id": item["prompt_id"],
                        "paraphrase_id": item["paraphrase_id"],
                        "base_prompt": item["base_prompt"],
                        "text": item["text"],
                        "response": cleaned,
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

                    b = bucket_name(item)
                    pid = item["prompt_id"]
                    bucket_done[b] += 1
                    base_done[pid] += 1
                    if base_done[pid] == base_totals[pid]:
                        done_tests += 1

                fout.flush()

                batch_dt = time.perf_counter() - t_batch
                elapsed = time.perf_counter() - t_start
                session_prompts += len(batch)
                done_prompts += len(batch)
                session_new_tokens += batch_new_tokens
                session_trunc += batch_trunc
                session_empty += batch_empty

                p_rate = session_prompts / elapsed if elapsed > 0 else 0.0
                tok_rate = session_new_tokens / elapsed if elapsed > 0 else 0.0
                batch_tok_rate = batch_new_tokens / batch_dt if batch_dt > 0 else 0.0
                remaining = len(pending) - session_prompts
                eta = (remaining / p_rate) if p_rate > 0 else -1.0

                free_b, total_b = torch.cuda.mem_get_info(0)
                last_item = batch[-1]
                last_tag = f"{last_item['prompt_id']}/{last_item['paraphrase_id']}"

                line = build_status_line(
                    model_label=args.model_label,
                    variant=args.variant,
                    done_prompts=done_prompts,
                    total_prompts=total_prompts,
                    done_tests=done_tests,
                    total_tests=total_tests,
                    batch_idx=batch_idx,
                    total_batches=total_batches,
                    ordered_buckets=ordered_buckets,
                    bucket_done=bucket_done,
                    bucket_totals=bucket_totals,
                    last_tag=last_tag,
                    batch_dt=batch_dt,
                    p_rate=p_rate,
                    tok_rate=tok_rate,
                    batch_tok_rate=batch_tok_rate,
                    session_new_tokens=session_new_tokens,
                    session_trunc=session_trunc,
                    session_empty=session_empty,
                    vram_used=(total_b - free_b) / (1024 ** 3),
                    vram_tot=total_b / (1024 ** 3),
                    elapsed=elapsed,
                    eta=eta,
                )
                write_status_file(status_path, line)
                emit_status(line, is_tty, vt_enabled, ui_state)

    except KeyboardInterrupt:
        if is_tty:
            sys.stdout.write("\n")
        print(
            f"Interrupted cleanly. Saved {done_prompts}/{total_prompts} prompts "
            f"({done_tests}/{total_tests} complete tests) to {out_path}. Re-run to resume."
        )
        return

    if is_tty:
        sys.stdout.write("\n")
    total_elapsed = time.perf_counter() - t_start
    print(
        f"Finished writing {out_path} | Prompts={done_prompts}/{total_prompts} | "
        f"Tests={done_tests}/{total_tests} | NewTokens={session_new_tokens:,} | "
        f"Truncated={session_trunc} | Empty={session_empty} | "
        f"TotalTime={fmt_duration(total_elapsed)}"
    )


if __name__ == "__main__":
    main()
