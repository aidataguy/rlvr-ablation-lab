import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def rolling_mean(vals, window):
    out = []
    for i in range(len(vals)):
        lo = max(0, i - window + 1)
        chunk = vals[lo : i + 1]
        out.append(sum(chunk) / len(chunk))
    return out


def plot_training_curves(outputs_dir, out_dir, window):
    run_dirs = sorted(glob.glob(os.path.join(outputs_dir, "*")))
    runs = []
    for d in run_dirs:
        cfg_p = os.path.join(d, "config.json")
        met_p = os.path.join(d, "metrics.jsonl")
        if not (os.path.isfile(cfg_p) and os.path.isfile(met_p)):
            continue
        with open(cfg_p, encoding="utf-8") as f:
            cfg = json.load(f)
        rows = []
        with open(met_p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
        if rows:
            label = (
                f"{cfg['loss_type']} "
                f"(sr={cfg['effective_scale_rewards']}, mt={int(cfg['effective_mask_truncated'])})"
            )
            runs.append((label, rows))

    if not runs:
        print(f"No training runs found in {outputs_dir}; skipping training_curves.png")
        return

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    panels = [
        ("strict_ok_rate", "Strict Exact-Match Accuracy"),
        ("raw_math_ok_rate", "Raw Math Accuracy (ignores </think>)"),
        ("zero_std_total_frac", "Zero-Variance Group Frac (dead gradient)"),
        ("mean_chars", "Mean Completion Length (chars)"),
    ]
    for ax, (key, title) in zip(axes.flat, panels):
        for label, rows in runs:
            xs = [r["call"] for r in rows]
            ys = rolling_mean([r[key] for r in rows], window)
            ax.plot(xs, ys, label=label, linewidth=2)
        ax.set_title(title)
        ax.set_xlabel("Scoring call")
        ax.grid(alpha=0.3)

    axes[0, 0].legend(fontsize=8, loc="best")
    fig.suptitle(f"RLVR Training Diagnostics (rolling window={window})", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = os.path.join(out_dir, "training_curves.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path} ({len(runs)} runs)")


def plot_eval_comparison(eval_dir, out_dir):
    eval_files = sorted(glob.glob(os.path.join(eval_dir, "*.json")))
    evals = []
    for p in eval_files:
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        if data.get("splits"):
            evals.append(data)

    if not evals:
        print(f"No eval JSON files found in {eval_dir}; skipping eval_comparison.png")
        return

    split_names = sorted({s for e in evals for s in e["splits"].keys()})
    labels = [e["label"] for e in evals]
    x = list(range(len(labels)))
    width = 0.36

    fig, axes = plt.subplots(1, len(split_names), figsize=(6 * len(split_names), 5), squeeze=False)
    for ax, split in zip(axes[0], split_names):
        p1_vals, pk_vals = [], []
        k_val = 8
        for e in evals:
            m = e["splits"].get(split)
            if m is None:
                p1_vals.append(0.0)
                pk_vals.append(0.0)
                continue
            k_val = m.get("k", 8)
            p1_vals.append(m.get("strict_pass_at_1", 0.0))
            pk_vals.append(m.get(f"strict_pass_at_{k_val}", 0.0))

        b1 = ax.bar([i - width / 2 for i in x], p1_vals, width, label="strict pass@1")
        bk = ax.bar([i + width / 2 for i in x], pk_vals, width, label=f"strict pass@{k_val}")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.set_title(f"Eval Split: {split}")
        ax.set_ylabel("Accuracy")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)

        for bar in list(b1) + list(bk):
            h = bar.get_height()
            if h > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 0.015,
                    f"{h:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                )

    fig.suptitle("Held-Out ID & OOD Evaluation Comparison", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = os.path.join(out_dir, "eval_comparison.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path} ({len(evals)} checkpoints)")

    print("\nSummary Table:")
    for e in evals:
        for split in split_names:
            m = e["splits"].get(split)
            if not m:
                continue
            k_val = m.get("k", 8)
            print(
                f"  {e['label']:34s} | {split:8s} | "
                f"p@1={m['strict_pass_at_1']:.3f} p@{k_val}={m.get(f'strict_pass_at_{k_val}', 0.0):.3f} | "
                f"raw_p@1={m['raw_math_pass_at_1']:.3f} fmt={m['format_ok_rate']:.3f} | "
                f"trunc={m['truncated_or_unclosed_rate']:.3f} tok={m['mean_completion_tokens']:.1f}"
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-dir", default="outputs")
    parser.add_argument("--eval-dir", default="evals")
    parser.add_argument("--out-dir", default="plots")
    parser.add_argument("--window", type=int, default=10)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    plot_training_curves(args.outputs_dir, args.out_dir, args.window)
    plot_eval_comparison(args.eval_dir, args.out_dir)


if __name__ == "__main__":
    main()
