import os
import sys

if "--use-vllm" in sys.argv:
    os.environ["UNSLOTH_VLLM_STANDBY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
import json
import math
import random
import time

# Reuse exact generator, prompt builder, and AST verifier from train_rlvr.py
from train_rlvr import (
    FastLanguageModel,
    _generate_one,
    _is_format_ok,
    _score_math,
    build_prompt,
)

import torch


def pass_at_k(n: int, c: int, k: int) -> float:
    if n == 0 or k <= 0 or k > n:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def build_seen_signatures(n_samples: int, seed: int, n_nums: int) -> set[tuple]:
    rng = random.Random(seed)
    seen = set()
    while len(seen) < n_samples:
        p = _generate_one(rng, n_nums=n_nums)
        if p is None:
            continue
        seen.add((tuple(sorted(p["nums"])), p["target"]))
    return seen


def make_eval_puzzles(n_eval: int, seed: int, n_nums: int, exclude: set[tuple]) -> list[dict]:
    rng = random.Random(seed)
    rows, seen = [], set(exclude)
    while len(rows) < n_eval:
        p = _generate_one(rng, n_nums=n_nums)
        if p is None:
            continue
        sig = (tuple(sorted(p["nums"])), p["target"])
        if sig in seen:
            continue
        seen.add(sig)
        rows.append(p)
    return rows


def generate_with_vllm(model, prompts, n_samples, max_new_tokens, temperature, top_p, seed, lora_request):
    from vllm import SamplingParams

    sampling_params = SamplingParams(
        n=n_samples,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_new_tokens,
        seed=seed,
    )
    kwargs = {"lora_request": lora_request} if lora_request is not None else {}
    outputs = model.fast_generate(prompts, sampling_params=sampling_params, **kwargs)
    all_texts, all_tok_lens = [], []
    for req_out in outputs:
        all_texts.append([o.text for o in req_out.outputs])
        all_tok_lens.append([len(o.token_ids) for o in req_out.outputs])
    return all_texts, all_tok_lens


def generate_with_hf(model, tokenizer, prompts, n_samples, max_new_tokens, temperature, top_p, batch_size):
    model.eval()
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    all_texts, all_tok_lens = [], []
    with torch.inference_mode():
        for i in range(0, len(prompts), batch_size):
            batch_prompts = prompts[i : i + batch_size]
            enc = tokenizer(batch_prompts, return_tensors="pt", padding=True).to(model.device)
            prompt_len = enc["input_ids"].shape[1]
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=(temperature > 0),
                temperature=temperature if temperature > 0 else None,
                top_p=top_p if temperature > 0 else None,
                num_return_sequences=n_samples,
                pad_token_id=tokenizer.pad_token_id,
            )
            for b in range(len(batch_prompts)):
                texts, lens = [], []
                for s in range(n_samples):
                    seq = gen[b * n_samples + s, prompt_len:]
                    eos_hits = (seq == tokenizer.eos_token_id).nonzero(as_tuple=True)[0]
                    eff_len = int(eos_hits[0].item()) + 1 if len(eos_hits) > 0 else int(seq.shape[0])
                    texts.append(tokenizer.decode(seq[:eff_len], skip_special_tokens=True))
                    lens.append(eff_len)
                all_texts.append(texts)
                all_tok_lens.append(lens)
    tokenizer.padding_side = orig_side
    return all_texts, all_tok_lens


def score_split(puzzles, all_texts, all_tok_lens, k_eval, max_new_tokens):
    strict_p1, strict_pk = [], []
    raw_p1, raw_pk = [], []
    fmt_hits, trunc_hits, tok_lens = [], [], []
    samples = []

    for p, texts, lens in zip(puzzles, all_texts, all_tok_lens):
        n = len(texts)
        c_strict, c_raw = 0, 0
        for t, tl in zip(texts, lens):
            raw_ok, strict_ok = _score_math(t, p["nums"], p["target"])
            c_raw += int(raw_ok > 0)
            c_strict += int(strict_ok > 0)
            fmt_hits.append(int(_is_format_ok(t)))
            trunc_hits.append(int(t.count("</answer>") == 0 or tl >= max_new_tokens))
            tok_lens.append(tl)

        strict_p1.append(pass_at_k(n, c_strict, 1))
        strict_pk.append(pass_at_k(n, c_strict, k_eval))
        raw_p1.append(pass_at_k(n, c_raw, 1))
        raw_pk.append(pass_at_k(n, c_raw, k_eval))

        if len(samples) < 5:
            samples.append({
                "nums": p["nums"],
                "target": p["target"],
                "c_strict": c_strict,
                "c_raw": c_raw,
                "n": n,
                "first_completion": texts[0][:1000],
            })

    m = len(puzzles)
    total_gens = max(1, len(tok_lens))
    return {
        "n_puzzles": m,
        "n_samples_per_puzzle": len(all_texts[0]) if all_texts else 0,
        "k": k_eval,
        "strict_pass_at_1": round(sum(strict_p1) / m, 4),
        f"strict_pass_at_{k_eval}": round(sum(strict_pk) / m, 4),
        "raw_math_pass_at_1": round(sum(raw_p1) / m, 4),
        f"raw_math_pass_at_{k_eval}": round(sum(raw_pk) / m, 4),
        "format_ok_rate": round(sum(fmt_hits) / total_gens, 4),
        "truncated_or_unclosed_rate": round(sum(trunc_hits) / total_gens, 4),
        "mean_completion_tokens": round(sum(tok_lens) / total_gens, 1),
    }, samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="unsloth/Qwen3-1.7B-Base")
    parser.add_argument("--lora-path", default="none", help="Path to final_lora dir, or 'none' for base model")
    parser.add_argument("--label", default="")
    parser.add_argument("--use-vllm", action="store_true", default=False)
    parser.add_argument("--chat-template", action="store_true", default=False)
    parser.add_argument("--dtype", choices=["bf16", "fp16"], default="fp16")
    parser.add_argument("--load-in-4bit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--train-n-nums", type=int, default=4)
    parser.add_argument("--train-samples", type=int, default=1200)
    parser.add_argument("--train-seed", type=int, default=42)
    parser.add_argument("--id-eval-n", type=int, default=100)
    parser.add_argument("--ood-eval-n", type=int, default=100)
    parser.add_argument("--ood-n-nums", type=int, default=5)
    parser.add_argument("--id-seed", type=int, default=1001)
    parser.add_argument("--ood-seed", type=int, default=2002)
    parser.add_argument("--n-samples", type=int, default=8)
    parser.add_argument("--k-eval", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-seq-length", type=int, default=1280)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--hf-batch-size", type=int, default=2)
    parser.add_argument("--gpu-util", type=float, default=0.80)
    parser.add_argument("--out-file", required=True)
    args = parser.parse_args()

    k_eval = min(args.k_eval, args.n_samples)
    has_lora = args.lora_path.lower() != "none"
    torch_dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16

    lora_rank = 16
    if has_lora:
        cfg_path = os.path.join(args.lora_path, "adapter_config.json")
        if os.path.isfile(cfg_path):
            with open(cfg_path, encoding="utf-8") as f:
                lora_rank = int(json.load(f).get("r", 16))

    vllm_kwargs = (
        {"max_lora_rank": max(lora_rank, 16), "gpu_memory_utilization": args.gpu_util}
        if args.use_vllm
        else {}
    )
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_seq_length,
        dtype=torch_dtype,
        load_in_4bit=args.load_in_4bit,
        fast_inference=args.use_vllm,
        **vllm_kwargs,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    lora_request = None
    if has_lora:
        if args.use_vllm:
            # Initialize PeftModel wrapper first so model.load_lora exists reliably across Unsloth releases
            model = FastLanguageModel.get_peft_model(
                model,
                r=lora_rank,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                lora_alpha=lora_rank * 2,
                use_gradient_checkpointing="unsloth",
                random_state=42,
            )
            lora_request = model.load_lora(args.lora_path)
        else:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, args.lora_path)

    train_sigs = build_seen_signatures(args.train_samples, args.train_seed, args.train_n_nums)
    id_puzzles = make_eval_puzzles(args.id_eval_n, args.id_seed, args.train_n_nums, exclude=train_sigs)
    ood_puzzles = make_eval_puzzles(args.ood_eval_n, args.ood_seed, args.ood_n_nums, exclude=set())

    label = args.label or (os.path.basename(os.path.dirname(os.path.abspath(args.lora_path))) if has_lora else "base")
    results = {
        "label": label,
        "model": args.model,
        "lora_path": args.lora_path,
        "use_vllm": args.use_vllm,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "splits": {},
        "sample_traces": {},
    }

    for split_name, puzzles in [(f"id_{args.train_n_nums}num", id_puzzles), (f"ood_{args.ood_n_nums}num", ood_puzzles)]:
        prompts = [build_prompt(p["nums"], p["target"], tokenizer, args.chat_template) for p in puzzles]
        t0 = time.time()
        if args.use_vllm:
            texts, lens = generate_with_vllm(
                model, prompts, args.n_samples, args.max_new_tokens,
                args.temperature, args.top_p, args.id_seed, lora_request
            )
        else:
            texts, lens = generate_with_hf(
                model, tokenizer, prompts, args.n_samples, args.max_new_tokens,
                args.temperature, args.top_p, args.hf_batch_size
            )
        metrics, traces = score_split(puzzles, texts, lens, k_eval, args.max_new_tokens)
        metrics["elapsed_sec"] = round(time.time() - t0, 1)
        results["splits"][split_name] = metrics
        results["sample_traces"][split_name] = traces
        print(f"[{label} | {split_name}] {json.dumps(metrics)}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out_file)), exist_ok=True)
    with open(args.out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved eval -> {args.out_file}")


if __name__ == "__main__":
    main()
