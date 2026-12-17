import os
import sys

# Must be set BEFORE importing unsloth when running with vLLM.
if "--use-vllm" in sys.argv:
    os.environ["UNSLOTH_VLLM_STANDBY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
import ast
import json
import operator
import random
import re
import time
from collections import defaultdict
from fractions import Fraction

import unsloth
from unsloth import FastLanguageModel  # Keep before trl imports so Unsloth patches GRPOTrainer.

import torch
import transformers
import trl
from datasets import Dataset
from trl import GRPOConfig, GRPOTrainer

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}

_FORMAT_RE = re.compile(r".*?</think>\s*<answer>[^<]+</answer>\s*", flags=re.DOTALL)
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", flags=re.DOTALL)


def _as_text(completion) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion and isinstance(completion[0], dict):
        return str(completion[0].get("content", ""))
    return str(completion)


def _generate_one(rng: random.Random, n_nums: int = 4) -> dict | None:
    """Construct a guaranteed-solvable Countdown puzzle using exact integer arithmetic."""
    nums = [rng.randint(1, 20) for _ in range(n_nums)]
    pool = list(nums)
    while len(pool) > 1:
        i, j = rng.sample(range(len(pool)), 2)
        a, b = pool[i], pool[j]
        ops = [("+", a + b), ("*", a * b)]
        if a > b:
            ops.append(("-", a - b))
        if b > 0 and a % b == 0:
            ops.append(("/", a // b))
        _, val = rng.choice(ops)
        if abs(val) > 500:
            return None
        for idx in sorted((i, j), reverse=True):
            pool.pop(idx)
        pool.append(val)
    target = pool[0]
    if target < 10 or target > 99 or target in nums:
        return None
    return {"nums": nums, "target": target}


def build_prompt(nums: list[int], target: int, tokenizer, use_chat_template: bool) -> str:
    user_msg = (
        f"Using the numbers {nums}, create an equation that equals {target}. "
        "You can use basic arithmetic operations (+, -, *, /) and each number can only be used once. "
        "Show your work in <think> </think> tags. Return only the final expression (no '=' sign) "
        "in <answer> </answer> tags, for example <answer>(1 + 2) * 3</answer>."
    )
    if use_chat_template:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return (
        "A conversation between User and Assistant. The user asks a question, and the Assistant solves it. "
        "The assistant first thinks about the reasoning process in the mind and then provides the user with the answer.\n"
        f"User: {user_msg}\n"
        "Assistant: Let me solve this step by step.\n<think>"
    )


def make_dataset(
    n_samples: int,
    seed: int,
    tokenizer,
    n_nums: int = 4,
    use_chat_template: bool = False,
) -> Dataset:
    rng = random.Random(seed)
    rows, seen = [], set()
    while len(rows) < n_samples:
        p = _generate_one(rng, n_nums=n_nums)
        if p is None:
            continue
        sig = (tuple(sorted(p["nums"])), p["target"])
        if sig in seen:
            continue
        seen.add(sig)
        rows.append(
            {
                "prompt": build_prompt(p["nums"], p["target"], tokenizer, use_chat_template),
                "nums": p["nums"],
                "target": p["target"],
            }
        )
    return Dataset.from_list(rows)


def safe_eval_expr(expr: str) -> tuple[Fraction, list[int]]:
    """Evaluate a pure binary arithmetic expression with exact Fractions (no eval)."""
    expr = expr.strip()
    if not expr or len(expr) > 80:
        raise ValueError("Invalid expression length")
    tree = ast.parse(expr, mode="eval")
    used_nums: list[int] = []

    def _walk(node) -> Fraction:
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            used_nums.append(node.value)
            return Fraction(node.value, 1)
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left = _walk(node.left)
            right = _walk(node.right)
            if isinstance(node.op, ast.Div) and right == 0:
                raise ZeroDivisionError
            return _BIN_OPS[type(node.op)](left, right)
        raise ValueError("Disallowed syntax in answer")

    return _walk(tree.body), used_nums


def _is_format_ok(text: str) -> bool:
    return (
        text.count("</think>") == 1
        and text.count("<answer>") == 1
        and text.count("</answer>") == 1
        and _FORMAT_RE.fullmatch(text) is not None
    )


def _score_math(text: str, row_nums: list[int], row_target: int) -> tuple[float, float]:
    """Return (raw_math_ok, strict_ok) where strict_ok also requires one </think> tag."""
    matches = _ANSWER_RE.findall(text)
    raw_ok = 0.0
    if len(matches) == 1:
        try:
            val, used = safe_eval_expr(matches[0])
            if sorted(used) == sorted(row_nums) and val == Fraction(row_target, 1):
                raw_ok = 1.0
        except (SyntaxError, ValueError, ZeroDivisionError, RecursionError, OverflowError):
            raw_ok = 0.0
    strict_ok = raw_ok if text.count("</think>") == 1 else 0.0
    return raw_ok, strict_ok


def format_reward(completions, **kwargs) -> list[float]:
    return [0.2 if _is_format_ok(_as_text(c)) else 0.0 for c in completions]


def make_correctness_reward(sample_log_path: str, metrics_log_path: str, print_every: int = 10):
    state = {"call": 0}

    def correctness_reward(completions, nums, target, **kwargs) -> list[float]:
        texts = [_as_text(c) for c in completions]
        strict_rewards: list[float] = []
        raw_scores: list[float] = []
        fmt_scores: list[float] = []
        grouped_total: dict[tuple, list[float]] = defaultdict(list)
        grouped_strict: dict[tuple, list[float]] = defaultdict(list)

        for text, row_nums, row_target in zip(texts, nums, target):
            raw_ok, strict_ok = _score_math(text, row_nums, row_target)
            fmt = 0.2 if _is_format_ok(text) else 0.0
            strict_rewards.append(strict_ok)
            raw_scores.append(raw_ok)
            fmt_scores.append(fmt)

            key = (tuple(row_nums), int(row_target))
            grouped_total[key].append(fmt + strict_ok)
            grouped_strict[key].append(strict_ok)

        n = len(texts)
        if n > 0:
            total_groups = [v for v in grouped_total.values() if len(v) > 1]
            math_groups = [v for v in grouped_strict.values() if len(v) > 1]
            zero_std_total = (
                sum(1 for v in total_groups if len(set(v)) == 1) / len(total_groups)
                if total_groups
                else 0.0
            )
            zero_std_math = (
                sum(1 for v in math_groups if len(set(v)) == 1) / len(math_groups)
                if math_groups
                else 0.0
            )
            metrics = {
                "call": state["call"],
                "n_completions": n,
                "strict_ok_rate": round(sum(strict_rewards) / n, 4),
                "raw_math_ok_rate": round(sum(raw_scores) / n, 4),
                "format_ok_rate": round(sum(1 for f in fmt_scores if f > 0) / n, 4),
                "no_answer_close_frac": round(sum(1 for t in texts if t.count("</answer>") == 0) / n, 4),
                "zero_std_total_frac": round(zero_std_total, 4),
                "zero_std_math_frac": round(zero_std_math, 4),
                "mean_chars": round(sum(len(t) for t in texts) / n, 1),
            }
            with open(metrics_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(metrics) + "\n")

            sample = {
                "call": state["call"],
                "nums": nums[0],
                "target": target[0],
                "reward_strict": strict_rewards[0],
                "reward_raw_math": raw_scores[0],
                "reward_format": fmt_scores[0],
                "len_chars": len(texts[0]),
                "completion": texts[0][:1200],
            }
            with open(sample_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(sample) + "\n")

            if state["call"] == 0 or state["call"] % print_every == 0:
                print(
                    f"[diag call={state['call']}] strict={metrics['strict_ok_rate']:.2f} "
                    f"raw_math={metrics['raw_math_ok_rate']:.2f} fmt={metrics['format_ok_rate']:.2f} "
                    f"zero_std_tot={metrics['zero_std_total_frac']:.2f} "
                    f"no_ans={metrics['no_answer_close_frac']:.2f} chars={metrics['mean_chars']:.0f}"
                )

        state["call"] += 1
        return strict_rewards

    return correctness_reward


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="unsloth/Qwen3-0.6B-unsloth-bnb-4bit")
    parser.add_argument("--use-vllm", action="store_true", default=False)
    parser.add_argument("--chat-template", action="store_true", default=False)
    parser.add_argument("--loss-type", choices=["grpo", "dr_grpo", "dapo"], default="dr_grpo")
    parser.add_argument("--scale-rewards", choices=["auto", "group", "none", "batch"], default="auto")
    parser.add_argument("--mask-truncated", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--dtype", choices=["bf16", "fp16"], default="bf16")
    parser.add_argument("--load-in-4bit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--save-steps", type=int, default=50)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--n-nums", type=int, default=3)
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument("--max-completion-length", type=int, default=256)
    parser.add_argument("--num-generations", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--gpu-util", type=float, default=0.80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report-to", default="none")
    parser.add_argument("--output-root", default="outputs")
    parser.add_argument("--print-every", type=int, default=10)
    args = parser.parse_args()

    if (args.batch_size * args.grad_accum) % args.num_generations != 0:
        raise ValueError("batch_size * grad_accum must be divisible by num_generations.")

    default_scale = {"grpo": "group", "dr_grpo": "none", "dapo": "batch"}
    scale_rewards = default_scale[args.loss_type] if args.scale_rewards == "auto" else args.scale_rewards

    ts = time.strftime("%Y%m%d_%H%M%S")
    run_name = f"{args.loss_type}_sr-{scale_rewards}_mt-{int(args.mask_truncated)}_{args.dtype}_s{args.seed}"
    run_tag = f"{run_name}_{ts}"
    out_dir = os.path.join(args.output_root, run_tag)
    os.makedirs(out_dir, exist_ok=True)
    sample_log_path = os.path.join(out_dir, "samples.jsonl")
    metrics_log_path = os.path.join(out_dir, "metrics.jsonl")

    torch_dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    vllm_kwargs = (
        {"max_lora_rank": args.lora_rank, "gpu_memory_utilization": args.gpu_util}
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

    dataset = make_dataset(
        args.samples,
        seed=args.seed,
        tokenizer=tokenizer,
        n_nums=args.n_nums,
        use_chat_template=args.chat_template,
    )
    sample_prompt_tokens = len(tokenizer(dataset[0]["prompt"]).input_ids)

    config = {
        **vars(args),
        "run_tag": run_tag,
        "effective_scale_rewards": scale_rewards,
        "effective_mask_truncated": args.mask_truncated,
        "dataset_size": len(dataset),
        "sample_prompt_tokens": sample_prompt_tokens,
        "versions": {
            "torch": torch.__version__,
            "transformers": getattr(transformers, "__version__", "unknown"),
            "trl": getattr(trl, "__version__", "unknown"),
            "unsloth": getattr(unsloth, "__version__", "unknown"),
        },
    }
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    print(f"Run: {run_tag} | vLLM: {args.use_vllm} | chat_template: {args.chat_template}")
    print(f"Dataset: {len(dataset)} puzzles | sample_prompt_tokens={sample_prompt_tokens}")
    print("Sample puzzle:", dataset[0]["nums"], "->", dataset[0]["target"])

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_rank,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=args.lora_rank * 2,
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
    )

    training_args = GRPOConfig(
        output_dir=out_dir,
        run_name=run_name,
        use_vllm=False,  # Unsloth's fast_inference=True handles vLLM when --use-vllm is passed.
        loss_type=args.loss_type,
        scale_rewards=scale_rewards,
        mask_truncated_completions=args.mask_truncated,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        max_steps=args.steps,
        learning_rate=args.lr,
        beta=0.0,
        temperature=1.0,
        warmup_steps=min(10, max(1, args.steps // 10)),
        lr_scheduler_type="cosine",
        optim="adamw_8bit",
        weight_decay=0.01,
        logging_steps=1,
        save_steps=min(args.save_steps, args.steps),
        save_total_limit=2,
        bf16=(args.dtype == "bf16"),
        fp16=(args.dtype == "fp16"),
        seed=args.seed,
        report_to=args.report_to,
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[
            format_reward,
            make_correctness_reward(sample_log_path, metrics_log_path, print_every=args.print_every),
        ],
        args=training_args,
        train_dataset=dataset,
    )

    trainer.train()
    trainer.save_model(os.path.join(out_dir, "final_lora"))
    print(f"Done. LoRA: {out_dir}/final_lora | Metrics: {metrics_log_path} | Traces: {sample_log_path}")


if __name__ == "__main__":
    main()
