"""
Publication-Quality Visualization & Consolidated Results Builder
Generates 8 high-resolution (300 DPI) PNG graphs in evaluation/graphs/
and builds evaluation/results/consolidated_results.json from actual measurements
for Original GPT-2 (MHA: SDPA & Eager) and Block-Chunked Rolling-Cache SW-A (W=128 & W=256).
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EVAL_DIR = os.path.join(REPO_ROOT, "evaluation")
BENCH_DIR = os.path.join(EVAL_DIR, "benchmarks")
GRAPHS_DIR = os.path.join(EVAL_DIR, "graphs")
RESULTS_DIR = os.path.join(EVAL_DIR, "results")

STYLE = {
    "original_sdpa": {"label": "Original GPT-2 (MHA - SDPA)", "color": "#1f77b4", "marker": "o", "ls": "-"},
    "original_eager": {"label": "Original GPT-2 (MHA - Eager)", "color": "#2ca02c", "marker": "s", "ls": "--"},
    "swa_128": {"label": "Block-Chunked SW-A (W=128)", "color": "#ff7f0e", "marker": "^", "ls": "-."},
    "swa_256": {"label": "Block-Chunked SW-A (W=256)", "color": "#d62728", "marker": "D", "ls": "-"},
}
VARIANTS = ["original_sdpa", "original_eager", "swa_128", "swa_256"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.fontsize": 8.2,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def load_all_data():
    df_inf = pd.read_csv(os.path.join(BENCH_DIR, "inference_results.csv"))
    df_mem = pd.read_csv(os.path.join(BENCH_DIR, "memory_results.csv"))
    df_tr_bench = pd.read_csv(os.path.join(BENCH_DIR, "training_bench_results.csv"))
    df_qual = pd.read_csv(os.path.join(BENCH_DIR, "quality_results.csv"))
    df_tr_traj = pd.read_csv(os.path.join(BENCH_DIR, "training_results.csv"))

    with open(os.path.join(RESULTS_DIR, "benchmark_summary.json")) as f:
        bench_sum = json.load(f)
    with open(os.path.join(RESULTS_DIR, "training_summaries.json")) as f:
        train_sums = json.load(f)
    return df_inf, df_mem, df_tr_bench, df_qual, df_tr_traj, bench_sum, train_sums


def plot_inference_latency(df_inf):
    sub = df_inf[df_inf["experiment"] == "seq_len_scaling"]
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0))

    for v in VARIANTS:
        d = sub[sub["variant"] == v].sort_values("seq_len")
        st = STYLE[v]
        axes[0].errorbar(
            d["seq_len"], d["prefill_ms_mean"], yerr=d["prefill_ms_std"],
            label=st["label"], color=st["color"], marker=st["marker"], linestyle=st["ls"],
            linewidth=2, capsize=3, markersize=5.5,
        )
        for x, y in zip(d["seq_len"], d["prefill_ms_mean"]):
            if x == 2048:
                dy = 4 if v in ("original_eager", "swa_128") else (-10 if v == "original_sdpa" else 5)
                axes[0].annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, dy),
                                 ha="center", fontsize=7.5, color=st["color"])

        axes[1].errorbar(
            d["seq_len"], d["latency_per_token_ms_mean"], yerr=d["latency_per_token_ms_std"],
            label=st["label"], color=st["color"], marker=st["marker"], linestyle=st["ls"],
            linewidth=2, capsize=3, markersize=5.5,
        )
        for x, y in zip(d["seq_len"], d["latency_per_token_ms_mean"]):
            if x in (1024, 2048):
                dy = 6 if v == "original_eager" else (-11 if v == "original_sdpa" else 5)
                if v == "swa_128" and x == 2048:
                    dy = -12
                axes[1].annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, dy),
                                 ha="center", fontsize=7.2, color=st["color"])

    axes[0].set_title("(a) Forward Prefill Latency vs. Sequence Length (B=1)")
    axes[0].set_xlabel("Sequence Length (tokens)")
    axes[0].set_ylabel("Prefill Latency (ms)")
    axes[0].set_xticks([128, 256, 512, 1024, 2048])
    axes[0].set_ylim(0, 49)
    axes[0].legend(loc="upper left")

    axes[1].set_title("(b) Decode Latency per Token vs. Sequence Length (Rolling KV Cache)")
    axes[1].set_xlabel("Total Sequence Length Reached (tokens)")
    axes[1].set_ylabel("Latency per Token (ms/token)")
    axes[1].set_xticks([128, 256, 512, 1024, 2048])
    axes[1].set_ylim(4.5, 9.2)
    axes[1].legend(loc="upper left")

    fig.suptitle("Inference Latency: Original GPT-2 (MHA) vs. Block-Chunked + Rolling-Cache SW-A [Mean ± SD, n=5]", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(GRAPHS_DIR, "inference_latency.png"))
    plt.close(fig)


def plot_memory_comparison(df_mem, df_tr_bench):
    sub_m = df_mem[df_mem["experiment"] == "seq_len_memory"]
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0))

    for v in VARIANTS:
        d = sub_m[sub_m["variant"] == v].sort_values("seq_len")
        st = STYLE[v]
        axes[0].plot(
            d["seq_len"], d["decode_peak_mem_mb"],
            label=f"{st['label']} (Decode)", color=st["color"], marker=st["marker"], linestyle=st["ls"],
            linewidth=2, markersize=5.5,
        )
        for x, y in zip(d["seq_len"], d["decode_peak_mem_mb"]):
            if x == 2048 and v in ("original_eager", "swa_256"):
                dy = 7 if v == "original_eager" else -12
                axes[0].annotate(f"{y:.0f}", (x, y), textcoords="offset points", xytext=(0, dy),
                                 ha="center", fontsize=7.5, color=st["color"])

    axes[0].set_title("(a) Peak Inference Decode GPU Memory vs. Sequence Length (B=1)")
    axes[0].set_xlabel("Sequence Length (tokens)")
    axes[0].set_ylabel("Peak GPU Memory Allocated (MB)")
    axes[0].set_xticks([128, 256, 512, 1024, 2048])
    axes[0].set_ylim(230, 580)
    axes[0].legend(loc="upper left")

    for v in VARIANTS:
        d = df_tr_bench[df_tr_bench["variant"] == v].sort_values("seq_len")
        st = STYLE[v]
        axes[1].plot(
            d["seq_len"], d["peak_train_mem_mb"] / 1024.0,
            label=st["label"], color=st["color"], marker=st["marker"], linestyle=st["ls"],
            linewidth=2, markersize=5.5,
        )
        for x, y in zip(d["seq_len"], d["peak_train_mem_mb"] / 1024.0):
            if x >= 512:
                dy = 7 if v in ("original_eager", "swa_128") else -12
                if v == "swa_256":
                    dy = 6 if x == 1024 else -12
                axes[1].annotate(f"{y:.2f} GB", (x, y), textcoords="offset points", xytext=(0, dy),
                                 ha="center", fontsize=7.3, color=st["color"])

    axes[1].axhline(11.99, color="gray", linestyle=":", linewidth=1.5, label="RTX 4070 Dedicated VRAM (11.99 GB)")
    axes[1].set_title("(b) Peak Training GPU Memory vs. Sequence Length (B=8, AdamW)")
    axes[1].set_xlabel("Training Block Length (tokens)")
    axes[1].set_ylabel("Peak Allocated GPU Memory (GB)")
    axes[1].set_xticks([128, 256, 512, 1024])
    axes[1].set_ylim(1.0, 21.5)
    axes[1].legend(loc="upper left")

    fig.suptitle("GPU Memory Consumption Comparison (bfloat16, RTX 4070)", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(GRAPHS_DIR, "memory_comparison.png"))
    plt.close(fig)


def plot_throughput_comparison(df_inf):
    sub_b = df_inf[df_inf["experiment"] == "batch_scaling"]
    sub_s = df_inf[df_inf["experiment"] == "seq_len_scaling"]
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0))

    batches = [1, 2, 4, 8, 16, 32]
    x = np.arange(len(batches))
    width = 0.20
    for idx, v in enumerate(VARIANTS):
        d = sub_b[sub_b["variant"] == v].sort_values("batch_size")
        st = STYLE[v]
        bars = axes[0].bar(
            x + (idx - 1.5) * width, d["tokens_per_sec_mean"], width,
            yerr=d["tokens_per_sec_std"], capsize=2.0,
            label=st["label"], color=st["color"], alpha=0.88, edgecolor="black", linewidth=0.5,
        )
        for bar, val, std in zip(bars, d["tokens_per_sec_mean"], d["tokens_per_sec_std"]):
            if bar.get_height() > 500:
                axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + std + 80, f"{val:.0f}",
                             ha="center", va="bottom", fontsize=6.3, rotation=90)

    axes[0].set_title("(a) Decode Throughput vs. Batch Size (L=256)")
    axes[0].set_xlabel("Batch Size")
    axes[0].set_ylabel("Throughput (tokens/sec)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([str(b) for b in batches])
    axes[0].set_ylim(0, 6100)
    axes[0].legend(loc="upper left")

    for v in VARIANTS:
        d = sub_s[sub_s["variant"] == v].sort_values("seq_len")
        st = STYLE[v]
        axes[1].errorbar(
            d["seq_len"], d["tokens_per_sec_mean"], yerr=d["tokens_per_sec_std"],
            label=st["label"], color=st["color"], marker=st["marker"], linestyle=st["ls"],
            linewidth=2, capsize=2.5, markersize=5.5,
        )
        for sx, sy in zip(d["seq_len"], d["tokens_per_sec_mean"]):
            if sx in (1024, 2048):
                dy = 7 if v == "original_sdpa" else (-12 if v == "original_eager" else 5)
                if v == "swa_256" and sx == 2048:
                    dy = -11
                axes[1].annotate(f"{sy:.0f}", (sx, sy), textcoords="offset points", xytext=(0, dy),
                                 ha="center", fontsize=7.3, color=st["color"])

    axes[1].set_title("(b) Decode Throughput vs. Sequence Length (B=1)")
    axes[1].set_xlabel("Sequence Length (tokens)")
    axes[1].set_ylabel("Throughput (tokens/sec)")
    axes[1].set_xticks([128, 256, 512, 1024, 2048])
    axes[1].set_ylim(100, 215)
    axes[1].legend(loc="lower left")

    fig.suptitle("Autoregressive Generation Throughput (tokens/sec, Mean ± SD, n=5)", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(GRAPHS_DIR, "throughput_comparison.png"))
    plt.close(fig)


def plot_training_time(df_tr_bench, train_sums):
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0))

    seq_lens = [128, 256, 512, 1024]
    x = np.arange(len(seq_lens))
    width = 0.20
    for idx, v in enumerate(VARIANTS):
        d = df_tr_bench[df_tr_bench["variant"] == v].sort_values("seq_len")
        st = STYLE[v]
        bars = axes[0].bar(
            x + (idx - 1.5) * width, d["step_time_ms_mean"], width,
            yerr=d["step_time_ms_std"], capsize=2.0,
            label=st["label"], color=st["color"], alpha=0.88, edgecolor="black", linewidth=0.5,
        )
        for bar, val in zip(bars, d["step_time_ms_mean"]):
            axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.12, f"{val:.0f}",
                         ha="center", va="bottom", fontsize=6.5, rotation=90)

    axes[0].set_yscale("log")
    axes[0].set_title("(a) Training Step Time vs. Block Length (B=8, Log Scale)")
    axes[0].set_xlabel("Sequence Length (tokens)")
    axes[0].set_ylabel("Time per Optimization Step (ms, log)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([str(s) for s in seq_lens])
    axes[0].set_ylim(20, 18000)
    axes[0].legend(loc="upper left")

    df_sum = pd.DataFrame(train_sums)
    exps = ["train_scratch", "finetune_pretrained"]
    exp_labels = ["Matched Scratch\n(400 steps, B=8x4, L=256)", "Matched Fine-Tuning\n(250 steps, B=8x4, L=256)"]
    x2 = np.arange(len(exps))
    for idx, v in enumerate(VARIANTS):
        vals = [df_sum[(df_sum["experiment"] == e) & (df_sum["variant"] == v)]["total_train_s"].iloc[0] for e in exps]
        step_ms = [df_sum[(df_sum["experiment"] == e) & (df_sum["variant"] == v)]["step_time_ms_mean"].iloc[0] for e in exps]
        st = STYLE[v]
        bars = axes[1].bar(
            x2 + (idx - 1.5) * width, vals, width,
            label=st["label"], color=st["color"], alpha=0.88, edgecolor="black", linewidth=0.5,
        )
        for bar, val, sms in zip(bars, vals, step_ms):
            axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 3,
                         f"{val:.0f}s\n({sms:.0f}ms)", ha="center", va="bottom", fontsize=6.5)

    axes[1].set_title("(b) Total Matched Training Time (Identical Batches & Seed)")
    axes[1].set_ylabel("Total Training Wall-Clock Time (seconds)")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(exp_labels)
    axes[1].set_ylim(0, max(df_sum["total_train_s"]) * 1.28)
    axes[1].legend(loc="upper right")

    fig.suptitle("Training Time Comparison: Step Latency & Total Wall-Clock Duration", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(GRAPHS_DIR, "training_time.png"))
    plt.close(fig)


def plot_perplexity_comparison(df_qual, train_sums):
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.1))

    zs = df_qual[df_qual["experiment"] == "zeroshot_pretrained_gpt2"]
    series_cfg = [
        ("original_sdpa", "Original GPT-2 (Full MHA)", "#1f77b4", "o", "-"),
        ("swa_512", "SW-A GPT-2 (W=512, zero-shot)", "#9467bd", "D", "--"),
        ("swa_256", "SW-A GPT-2 (W=256, zero-shot)", "#ff7f0e", "s", "--"),
        ("swa_128", "SW-A GPT-2 (W=128, zero-shot)", "#d62728", "^", "-"),
        ("swa_64", "SW-A GPT-2 (W=64, zero-shot)", "#8c564b", "v", ":"),
    ]
    for var, lbl, col, mk, ls in series_cfg:
        d = zs[zs["variant"] == var].sort_values("seq_len")
        axes[0].plot(d["seq_len"], d["perplexity"], label=lbl, color=col, marker=mk, linestyle=ls, linewidth=2, markersize=5.5)

    fm128 = df_qual[(df_qual["experiment"] == "final_model_25k_scratch") & (df_qual["variant"] == "swa_128_25k_trained")].sort_values("seq_len")
    if len(fm128) > 0:
        axes[0].plot(fm128["seq_len"], fm128["perplexity"], label="SW-A W=128 (Legacy 25k+ multi-stage, L=256)", color="#17becf", marker="*", linestyle="-.", linewidth=2.0, markersize=8)

    fm256 = df_qual[(df_qual["experiment"] == "final_model_25k_scratch") & (df_qual["variant"] == "swa_256_25k_trained")].sort_values("seq_len")
    if len(fm256) > 0:
        axes[0].plot(fm256["seq_len"], fm256["perplexity"], label="SW-A W=256 (New 25k single-run, L=512)", color="#2ca02c", marker="P", linestyle="-", linewidth=2.2, markersize=7.5)

    axes[0].set_yscale("log")
    axes[0].set_title("(a) Validation Perplexity vs. Sequence Length (Log Scale)")
    axes[0].set_xlabel("Evaluation Sequence Length (tokens)")
    axes[0].set_ylabel("Perplexity (PPL, lower is better)")
    axes[0].set_xticks([128, 256, 512, 1024])
    axes[0].legend(loc="upper left", fontsize=7.4)

    df_sum = pd.DataFrame(train_sums)
    categories = [
        "Matched Scratch\n(400 steps, L=256)",
        "Zero-Shot Pretrained\n(OpenAI gpt2, L=256)",
        "Fine-Tuned Pretrained\n(250 steps, L=256)",
        "Fine-Tuned Pretrained\n(250 steps, L=512)",
    ]
    mha_vals = [
        df_sum[(df_sum["experiment"] == "train_scratch") & (df_sum["variant"] == "original_sdpa")]["final_ppl_256"].iloc[0],
        zs[(zs["variant"] == "original_sdpa") & (zs["seq_len"] == 256)]["perplexity"].iloc[0],
        df_sum[(df_sum["experiment"] == "finetune_pretrained") & (df_sum["variant"] == "original_sdpa")]["final_ppl_256"].iloc[0],
        df_sum[(df_sum["experiment"] == "finetune_pretrained") & (df_sum["variant"] == "original_sdpa")]["final_ppl_512"].iloc[0],
    ]
    swa128_vals = [
        df_sum[(df_sum["experiment"] == "train_scratch") & (df_sum["variant"] == "swa_128")]["final_ppl_256"].iloc[0],
        zs[(zs["variant"] == "swa_128") & (zs["seq_len"] == 256)]["perplexity"].iloc[0],
        df_sum[(df_sum["experiment"] == "finetune_pretrained") & (df_sum["variant"] == "swa_128")]["final_ppl_256"].iloc[0],
        df_sum[(df_sum["experiment"] == "finetune_pretrained") & (df_sum["variant"] == "swa_128")]["final_ppl_512"].iloc[0],
    ]
    swa256_vals = [
        df_sum[(df_sum["experiment"] == "train_scratch") & (df_sum["variant"] == "swa_256")]["final_ppl_256"].iloc[0],
        zs[(zs["variant"] == "swa_256") & (zs["seq_len"] == 256)]["perplexity"].iloc[0],
        df_sum[(df_sum["experiment"] == "finetune_pretrained") & (df_sum["variant"] == "swa_256")]["final_ppl_256"].iloc[0],
        df_sum[(df_sum["experiment"] == "finetune_pretrained") & (df_sum["variant"] == "swa_256")]["final_ppl_512"].iloc[0],
    ]
    x = np.arange(len(categories))
    w = 0.26
    b1 = axes[1].bar(x - w, mha_vals, w, label="Original GPT-2 (MHA)", color="#1f77b4", alpha=0.88, edgecolor="black", linewidth=0.5)
    b2 = axes[1].bar(x, swa256_vals, w, label="SW-A (W=256)", color="#d62728", alpha=0.88, edgecolor="black", linewidth=0.5)
    b3 = axes[1].bar(x + w, swa128_vals, w, label="SW-A (W=128)", color="#ff7f0e", alpha=0.88, edgecolor="black", linewidth=0.5)
    for bar, val in list(zip(b1, mha_vals)) + list(zip(b2, swa256_vals)) + list(zip(b3, swa128_vals)):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.07, f"{val:.1f}",
                     ha="center", va="bottom", fontsize=6.5, rotation=90)

    axes[1].set_yscale("log")
    axes[1].set_title("(b) Controlled Perplexity: MHA vs. SW-A (W=256) vs. SW-A (W=128)")
    axes[1].set_ylabel("Validation Perplexity (log, lower is better)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(categories, fontsize=8)
    axes[1].set_ylim(20, 6000)
    axes[1].legend(loc="upper right")

    fig.suptitle("Language-Model Quality: Perplexity Across Sequence Lengths, Windows & Training Regimes", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(GRAPHS_DIR, "perplexity_comparison.png"))
    plt.close(fig)


def plot_validation_loss(df_tr_traj):
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0))

    sc = df_tr_traj[df_tr_traj["experiment"] == "train_scratch"]
    for v in VARIANTS:
        d = sc[sc["variant"] == v].sort_values("step")
        st = STYLE[v]
        axes[0].plot(d["step"], d["val_loss_256"], label=f"{st['label']} (L=256)",
                     color=st["color"], marker=st["marker"], linestyle=st["ls"], linewidth=2, markersize=5)
    axes[0].set_title("(a) Matched From-Scratch Pre-Training (Seed=42, B=8x4)")
    axes[0].set_xlabel("Optimization Step")
    axes[0].set_ylabel("Validation Cross-Entropy Loss (NLL)")
    axes[0].legend(loc="upper right")

    ft = df_tr_traj[df_tr_traj["experiment"] == "finetune_pretrained"]
    for v in ["original_sdpa", "swa_256", "swa_128"]:
        d = ft[ft["variant"] == v].sort_values("step")
        st = STYLE[v]
        axes[1].plot(d["step"], d["val_loss_256"], label=f"{st['label']} (L=256)",
                     color=st["color"], marker=st["marker"], linestyle="-", linewidth=2, markersize=5)
        axes[1].plot(d["step"], d["val_loss_512"], label=f"{st['label']} (L=512)",
                     color=st["color"], marker=st["marker"], linestyle=":", linewidth=1.6, markersize=4, alpha=0.8)

    axes[1].set_title("(b) Pretrained Adaptation: W=256 vs. W=128 Recovery (lr=5e-5)")
    axes[1].set_xlabel("Fine-Tuning Step")
    axes[1].set_ylabel("Validation Cross-Entropy Loss (NLL)")
    axes[1].legend(loc="upper right", fontsize=7.4)

    fig.suptitle("Validation Loss Trajectories Under Identical Training Schedules", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(GRAPHS_DIR, "validation_loss.png"))
    plt.close(fig)


def plot_computational_complexity(df_inf, df_mem):
    sub_mha = df_inf[(df_inf["experiment"] == "seq_len_scaling") & (df_inf["variant"] == "original_eager")].sort_values("seq_len")
    sub_swa128 = df_inf[(df_inf["experiment"] == "seq_len_scaling") & (df_inf["variant"] == "swa_128")].sort_values("seq_len")
    sub_swa256 = df_inf[(df_inf["experiment"] == "seq_len_scaling") & (df_inf["variant"] == "swa_256")].sort_values("seq_len")

    sub_m_eager = df_mem[(df_mem["experiment"] == "seq_len_memory") & (df_mem["variant"] == "original_eager")].sort_values("seq_len")
    sub_m_swa128 = df_mem[(df_mem["experiment"] == "seq_len_memory") & (df_mem["variant"] == "swa_128")].sort_values("seq_len")

    L = sub_mha["seq_len"].values
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0))

    axes[0].plot(L, sub_mha["theo_dense_attn_flops"] / 1e9, label="Theoretical Causal MHA Attention: $O(n^2)$",
                 color="#1f77b4", marker="o", linestyle=":", linewidth=1.8)
    axes[0].plot(L, sub_mha["theo_sparse_swa_flops"] / 1e9, label="Theoretical Sparse SW-A (W=128): $O(n \\cdot w)$",
                 color="#2ca02c", marker="^", linestyle=":", linewidth=1.8)
    axes[0].plot(L, sub_mha["measured_flops"] / 1e9, label="Measured Forward FLOPs: Original MHA",
                 color="#1f77b4", marker="s", linestyle="-", linewidth=2.2)
    axes[0].plot(L, sub_swa256["measured_flops"] / 1e9, label="Measured Forward FLOPs: Block-Chunked SW-A (W=256)",
                 color="#d62728", marker="D", linestyle="-", linewidth=2.2)
    axes[0].plot(L, sub_swa128["measured_flops"] / 1e9, label="Measured Forward FLOPs: Block-Chunked SW-A (W=128)",
                 color="#ff7f0e", marker="^", linestyle="-.", linewidth=2.2)

    for x_val, fm, fs128 in zip(L, sub_mha["measured_flops"]/1e9, sub_swa128["measured_flops"]/1e9):
        if x_val >= 512:
            axes[0].annotate(f"{fm:.0f}G", (x_val, fm), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.5, color="#1f77b4")
            axes[0].annotate(f"{fs128:.0f}G", (x_val, fs128), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=7.5, color="#ff7f0e")

    axes[0].set_yscale("log")
    axes[0].set_title("(a) Theoretical Attention vs. Actual Measured Total Forward FLOPs")
    axes[0].set_xlabel("Sequence Length $n$ (tokens)")
    axes[0].set_ylabel("GFLOPs per Forward Pass (B=1, log)")
    axes[0].set_xticks(L)
    axes[0].set_ylim(0.15, 2500)
    axes[0].legend(loc="lower right", fontsize=7.3)

    axes[1].plot(L, sub_m_eager["theo_dense_attn_tensor_mb"], label="Theoretical Dense Attention Matrix: $O(n^2)$ (MB)",
                 color="#1f77b4", marker="o", linestyle=":", linewidth=2)
    axes[1].plot(L, sub_m_eager["theo_sparse_swa_tensor_mb"], label="Theoretical Sparse SW-A Matrix (W=128): $O(n \\cdot w)$ (MB)",
                 color="#2ca02c", marker="^", linestyle=":", linewidth=2)
    axes[1].plot(L, sub_m_eager["decode_peak_mem_mb"] - 244.61, label="Measured Decode Extra VRAM: Original Eager (MB)",
                 color="#1f77b4", marker="s", linestyle="-", linewidth=2)
    axes[1].plot(L, sub_m_swa128["decode_peak_mem_mb"] - 244.61, label="Measured Decode Extra VRAM: Rolling-Cache SW-A (MB)",
                 color="#d62728", marker="D", linestyle="-", linewidth=2)

    axes[1].set_title("(b) Theoretical Attention Memory vs. Measured Decode Peak Overhead")
    axes[1].set_xlabel("Sequence Length $n$ (tokens)")
    axes[1].set_ylabel("Memory above Static Weights (MB, B=1, bfloat16)")
    axes[1].set_xticks(L)
    axes[1].legend(loc="upper left", fontsize=7.5)

    fig.suptitle("Complexity Verification: Realized FLOPs & Memory Savings with Block-Chunked + Rolling-Cache SW-A", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(GRAPHS_DIR, "computational_complexity.png"))
    plt.close(fig)


def plot_performance_improvement(df_inf, df_mem, df_tr_bench):
    def pct_lower_better(base, swa):
        return ((base - swa) / base) * 100.0

    def pct_higher_better(base, swa):
        return ((swa - base) / base) * 100.0

    metrics = []
    # Compare Block-Chunked + Rolling-Cache SW-A (W=256) vs Original Eager & Original SDPA
    inf_2k = df_inf[(df_inf["experiment"] == "seq_len_scaling") & (df_inf["seq_len"] == 2048)]
    p_sdpa = inf_2k[inf_2k["variant"] == "original_sdpa"]["prefill_ms_mean"].iloc[0]
    p_eager = inf_2k[inf_2k["variant"] == "original_eager"]["prefill_ms_mean"].iloc[0]
    p_swa = inf_2k[inf_2k["variant"] == "swa_256"]["prefill_ms_mean"].iloc[0]
    metrics.append(("Prefill Latency (L=2048)", pct_lower_better(p_eager, p_swa), pct_lower_better(p_sdpa, p_swa)))

    d_sdpa = inf_2k[inf_2k["variant"] == "original_sdpa"]["latency_per_token_ms_mean"].iloc[0]
    d_eager = inf_2k[inf_2k["variant"] == "original_eager"]["latency_per_token_ms_mean"].iloc[0]
    d_swa = inf_2k[inf_2k["variant"] == "swa_256"]["latency_per_token_ms_mean"].iloc[0]
    metrics.append(("Decode Latency/Tok (L=2048)", pct_lower_better(d_eager, d_swa), pct_lower_better(d_sdpa, d_swa)))

    t_sdpa = inf_2k[inf_2k["variant"] == "original_sdpa"]["tokens_per_sec_mean"].iloc[0]
    t_eager = inf_2k[inf_2k["variant"] == "original_eager"]["tokens_per_sec_mean"].iloc[0]
    t_swa = inf_2k[inf_2k["variant"] == "swa_256"]["tokens_per_sec_mean"].iloc[0]
    metrics.append(("Decode Throughput (L=2048)", pct_higher_better(t_eager, t_swa), pct_higher_better(t_sdpa, t_swa)))

    f_sdpa = inf_2k[inf_2k["variant"] == "original_sdpa"]["measured_flops"].iloc[0]
    f_eager = inf_2k[inf_2k["variant"] == "original_eager"]["measured_flops"].iloc[0]
    f_swa = inf_2k[inf_2k["variant"] == "swa_256"]["measured_flops"].iloc[0]
    metrics.append(("Forward FLOPs (L=2048)", pct_lower_better(f_eager, f_swa), pct_lower_better(f_sdpa, f_swa)))

    inf_b32 = df_inf[(df_inf["experiment"] == "batch_scaling") & (df_inf["batch_size"] == 32)]
    b_sdpa = inf_b32[inf_b32["variant"] == "original_sdpa"]["tokens_per_sec_mean"].iloc[0]
    b_eager = inf_b32[inf_b32["variant"] == "original_eager"]["tokens_per_sec_mean"].iloc[0]
    b_swa = inf_b32[inf_b32["variant"] == "swa_256"]["tokens_per_sec_mean"].iloc[0]
    metrics.append(("Batch-32 Throughput (L=256)", pct_higher_better(b_eager, b_swa), pct_higher_better(b_sdpa, b_swa)))

    mem_2k = df_mem[(df_mem["experiment"] == "seq_len_memory") & (df_mem["seq_len"] == 2048)]
    m_sdpa = mem_2k[mem_2k["variant"] == "original_sdpa"]["decode_peak_mem_mb"].iloc[0]
    m_eager = mem_2k[mem_2k["variant"] == "original_eager"]["decode_peak_mem_mb"].iloc[0]
    m_swa = mem_2k[mem_2k["variant"] == "swa_256"]["decode_peak_mem_mb"].iloc[0]
    metrics.append(("Peak Decode VRAM (L=2048)", pct_lower_better(m_eager, m_swa), pct_lower_better(m_sdpa, m_swa)))

    tr_1k = df_tr_bench[df_tr_bench["seq_len"] == 1024]
    ts_sdpa = tr_1k[tr_1k["variant"] == "original_sdpa"]["step_time_ms_mean"].iloc[0]
    ts_eager = tr_1k[tr_1k["variant"] == "original_eager"]["step_time_ms_mean"].iloc[0]
    ts_swa = tr_1k[tr_1k["variant"] == "swa_256"]["step_time_ms_mean"].iloc[0]
    metrics.append(("Training Step Time (L=1024)", pct_lower_better(ts_eager, ts_swa), pct_lower_better(ts_sdpa, ts_swa)))

    tm_sdpa = tr_1k[tr_1k["variant"] == "original_sdpa"]["peak_train_mem_mb"].iloc[0]
    tm_eager = tr_1k[tr_1k["variant"] == "original_eager"]["peak_train_mem_mb"].iloc[0]
    tm_swa = tr_1k[tr_1k["variant"] == "swa_256"]["peak_train_mem_mb"].iloc[0]
    metrics.append(("Peak Train VRAM (L=1024)", pct_lower_better(tm_eager, tm_swa), pct_lower_better(tm_sdpa, tm_swa)))

    labels = [m[0] for m in metrics][::-1]
    vs_eager = [m[1] for m in metrics][::-1]
    vs_sdpa = [m[2] for m in metrics][::-1]

    y = np.arange(len(labels))
    h = 0.36
    fig, ax = plt.subplots(figsize=(12.0, 5.8))
    b1 = ax.barh(y + h/2, vs_eager, h, label="Block-Chunked SW-A (W=256) vs. Original GPT-2 (Eager)", color="#2ca02c", alpha=0.85, edgecolor="black", linewidth=0.5)
    b2 = ax.barh(y - h/2, vs_sdpa, h, label="Block-Chunked SW-A (W=256) vs. Original GPT-2 (SDPA)", color="#1f77b4", alpha=0.85, edgecolor="black", linewidth=0.5)

    ax.axvline(0, color="black", linewidth=1.2)
    for bar, val in list(zip(b1, vs_eager)) + list(zip(b2, vs_sdpa)):
        xpos = val - 1.8 if val < 0 else val + 1.8
        ha = "right" if val < 0 else "left"
        ax.text(xpos, bar.get_y() + bar.get_height()/2, f"{val:+.1f}%", va="center", ha=ha, fontsize=8)

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Relative Performance Change (%)  [Positive = Faster / Less Memory / Fewer FLOPs]")
    ax.set_title("Relative Efficiency Gains: Block-Chunked + Rolling-Cache SW-A (W=256) vs. Original Baselines", fontweight="bold")
    ax.set_xlim(-38, 98)
    ax.legend(loc="lower right", framealpha=0.95)
    fig.tight_layout()
    fig.savefig(os.path.join(GRAPHS_DIR, "performance_improvement.png"))
    plt.close(fig)


def build_consolidated_json(df_inf, df_mem, df_tr_bench, df_qual, bench_sum, train_sums):
    consolidated = {
        "system_specs": bench_sum["system_specs"],
        "native_2048_support": bench_sum["native_support"],
        "statistical_tests": bench_sum["stat_tests"],
        "inference_benchmarks": df_inf.to_dict(orient="records"),
        "memory_benchmarks": df_mem.to_dict(orient="records"),
        "training_step_benchmarks": df_tr_bench.to_dict(orient="records"),
        "quality_evaluations": df_qual.to_dict(orient="records"),
        "controlled_training_summaries": train_sums,
    }
    with open(os.path.join(RESULTS_DIR, "consolidated_results.json"), "w", encoding="utf-8") as f:
        json.dump(consolidated, f, indent=2)


def main():
    os.makedirs(GRAPHS_DIR, exist_ok=True)
    df_inf, df_mem, df_tr_bench, df_qual, df_tr_traj, bench_sum, train_sums = load_all_data()
    plot_inference_latency(df_inf)
    plot_memory_comparison(df_mem, df_tr_bench)
    plot_throughput_comparison(df_inf)
    plot_training_time(df_tr_bench, train_sums)
    plot_perplexity_comparison(df_qual, train_sums)
    plot_validation_loss(df_tr_traj)
    plot_computational_complexity(df_inf, df_mem)
    plot_performance_improvement(df_inf, df_mem, df_tr_bench)
    build_consolidated_json(df_inf, df_mem, df_tr_bench, df_qual, bench_sum, train_sums)
    print("[Done] Updated all 8 graphs in evaluation/graphs/ and evaluation/results/consolidated_results.json")


if __name__ == "__main__":
    main()
