import os
import sys

# Only enable vLLM standby mode when running with --use-vllm (e.g., on Kaggle/RunPod/Modal).
if "--use-vllm" in sys.argv:
    os.environ["UNSLOTH_VLLM_STANDBY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
import ast
import json
import operator
import random
import re
from fractions import Fraction

from unsloth import FastLanguageModel  # Keep before trl imports so Unsloth patches GRPOTrainer.

import torch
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


def build_prompt(nums: list[int], target: int) -> str:
    return (
        "A conversation between User and Assistant. The user asks a question, and the Assistant solves it. "
        "The assistant first thinks about the reasoning process in the mind and then provides the user with the answer.\n"
        f"User: Using the numbers {nums}, create an equation that equals {target}. "
        "You can use basic arithmetic operations (+, -, *, /) and each number can only be used once. "
        "Show your work in <think> </think> tags. And return the final equation (expression only, no '=' sign) "
        "in <answer> </answer> tags, for example <answer>(1 + 2) * 3</answer>.\n"
        "Assistant: Let me solve this step by step.\n<think>"
    )


def make_dataset(n_samples: int, seed: int, n_nums: int = 4) -> Dataset:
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
                "prompt": build_prompt(p["nums"], p["target"]),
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

    value = _walk(tree.body)
    return value, used_nums


def format_reward(completions, **kwargs) -> list[float]:
    rewards = []
    for c in completions:
        text = _as_text(c)
        ok = (
            text.count("</think>") == 1
            and text.count("<answer>") == 1
            and text.count("</answer>") == 1
            and _FORMAT_RE.fullmatch(text) is not None
        )
        rewards.append(0.2 if ok else 0.0)
    return rewards


def make_correctness_reward(sample_log_path: str):
    state = {"call": 0}

    def correctness_reward(completions, nums, target, **kwargs) -> list[float]:
        rewards = []
        for c, row_nums, row_target in zip(completions, nums, target):
            text = _as_text(c)
            matches = _ANSWER_RE.findall(text)
            score = 0.0
            if len(matches) == 1 and text.count("</think>") == 1:
                try:
                    val, used = safe_eval_expr(matches[0])
                    if sorted(used) == sorted(row_nums) and val == Fraction(row_target, 1):
                        score = 1.0
                except (SyntaxError, ValueError, ZeroDivisionError, RecursionError, OverflowError):
                    score = 0.0
            rewards.append(score)

        # Save one rollout per step so you can inspect reasoning traces live.
        if completions:
            record = {
                "call": state["call"],
                "nums": nums[0],
                "target": target[0],
                "reward": rewards[0],
                "completion": _as_text(completions[0])[:1000],
            }
            with open(sample_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
        state["call"] += 1
        return rewards

    return correctness_reward


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="unsloth/Qwen3-0.6B-unsloth-bnb-4bit")
    parser.add_argument("--use-vllm", action="store_true", default=False)
    parser.add_argument("--loss-type", choices=["grpo", "dr_grpo", "dapo"], default="dr_grpo")
    parser.add_argument("--dtype", choices=["bf16", "fp16"], default="bf16")
    parser.add_argument("--load-in-4bit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--steps", type=int, default=20)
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
    args = parser.parse_args()

    # TRL requires generation_batch_size (batch_size * grad_accum on 1 GPU) divisible by num_generations.
    if (args.batch_size * args.grad_accum) % args.num_generations != 0:
        raise ValueError("batch_size * grad_accum must be divisible by num_generations.")

    run_name = f"{args.loss_type}_{args.dtype}_s{args.seed}"
    out_dir = os.path.join("outputs", run_name)
    os.makedirs(out_dir, exist_ok=True)
    sample_log_path = os.path.join(out_dir, "samples.jsonl")

    scale_map = {"grpo": "group", "dr_grpo": "none", "dapo": "batch"}
    torch_dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16

    dataset = make_dataset(args.samples, seed=args.seed, n_nums=args.n_nums)
    print(f"Dataset ready: {len(dataset)} puzzles | Run: {run_name} | vLLM: {args.use_vllm}")
    print("Sample puzzle:", dataset[0]["nums"], "->", dataset[0]["target"])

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
        fast_inference=args.use_vllm,  # False locally on 4 GB VRAM
        **vllm_kwargs,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    sample_prompt_tokens = len(tokenizer(dataset[0]["prompt"]).input_ids)
    print(f"Sample prompt tokens: {sample_prompt_tokens} (max_completion_length={args.max_completion_length})")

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
        scale_rewards=scale_map[args.loss_type],
        mask_truncated_completions=(args.loss_type == "dapo"),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        max_steps=args.steps,
        learning_rate=args.lr,
        beta=0.0,  # Drops reference model from VRAM to save memory
        temperature=1.0,
        warmup_steps=5,
        lr_scheduler_type="cosine",
        optim="adamw_8bit",
        weight_decay=0.01,
        logging_steps=1,
        save_steps=min(25, args.steps),
        save_total_limit=2,
        bf16=(args.dtype == "bf16"),
        fp16=(args.dtype == "fp16"),
        seed=args.seed,
        report_to=args.report_to,
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[format_reward, make_correctness_reward(sample_log_path)],
        args=training_args,
        train_dataset=dataset,
    )

    trainer.train()
    trainer.save_model(os.path.join(out_dir, "final_lora"))
    print(f"Done. Saved LoRA to {out_dir}/final_lora | Traces in {sample_log_path}")


if __name__ == "__main__":
    main()
