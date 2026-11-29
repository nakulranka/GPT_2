"""
Scientific Quality & Matched Training Evaluation Suite
Evaluates Original GPT-2 (MHA: SDPA & Eager) vs Modified SW-A GPT-2 (W=128, plus ablations):
  1. Experiment Q1 (Zero-Shot Pretrained): Identical OpenAI 'gpt2' checkpoint evaluated
     at seq_len in [128, 256, 512, 1024] on nampdn-ai/tiny-webtext validation shard.
     Also includes W ablation (64, 128, 256, 512) and evaluates our 25k-step final_model.
  2. Experiment Q2 (Matched Training from Scratch): Identical random seed (42), identical
     data order, identical AdamW/LR/precision for 500 steps (eval every 50 steps).
  3. Experiment Q3 (Matched Pretrained Fine-Tuning): Identical OpenAI 'gpt2' checkpoint
     adapted for 300 steps on tiny-webtext to measure SWA perplexity recovery.

Metrics: Cross-Entropy Loss, Perplexity, Bits-per-Token, Top-1 & Top-5 Next-Token Accuracy,
Training Step Latency, Total Training Time, Peak Training VRAM.
"""

import os
import sys
import gc
import glob
import json
import math
import time
import argparse
import subprocess
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EVAL_DIR = os.path.join(REPO_ROOT, "evaluation")
BENCH_DIR = os.path.join(EVAL_DIR, "benchmarks")
RESULTS_DIR = os.path.join(EVAL_DIR, "results")


def build_validation_blocks(seq_lengths=(128, 256, 512, 1024), tokens_per_len=262144):
    """Build deterministic validation token blocks from official tiny-webtext val shard."""
    import torch
    local_src = os.path.join(REPO_ROOT, "transformers_repo", "src")
    if local_src not in sys.path:
        sys.path.insert(0, local_src)
    from transformers import GPT2TokenizerFast

    val_cache_file = os.path.join(RESULTS_DIR, "val_eval_blocks.pt")
    if os.path.exists(val_cache_file):
        return torch.load(val_cache_file, weights_only=False)

    tokenizer = GPT2TokenizerFast.from_pretrained(os.path.join(REPO_ROOT, "tokenizer_files"))
    cache_base = os.path.expanduser("~/.cache/huggingface/hub/datasets--nampdn-ai--tiny-webtext")
    val_files = sorted(glob.glob(os.path.join(cache_base, "**", "val", "**", "*.parquet"), recursive=True))
    if not val_files:
        raise FileNotFoundError("Could not find cached tiny-webtext validation parquet file.")

    table = pq.read_table(val_files[0], columns=["human"])
    texts = [table["human"][i].as_py() for i in range(min(4000, len(table)))]
    texts = [t for t in texts if t and isinstance(t, str) and len(t.strip()) > 40]

    encodings = tokenizer(texts, truncation=False, add_special_tokens=False)["input_ids"]
    eos_id = tokenizer.eos_token_id or 50256
    flat_tokens = []
    for enc in encodings:
        flat_tokens.extend(enc)
        flat_tokens.append(eos_id)
        if len(flat_tokens) >= tokens_per_len + 2048:
            break

    blocks_by_len = {}
    for L in seq_lengths:
        n_blocks = tokens_per_len // L
        usable = flat_tokens[: n_blocks * L]
        tensor = torch.tensor(usable, dtype=torch.long).view(n_blocks, L)
        blocks_by_len[L] = tensor
        print(f"[ValBuilder] L={L}: {n_blocks} blocks ({n_blocks * L:,} tokens)")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    torch.save(blocks_by_len, val_cache_file)
    return blocks_by_len


def import_variant_classes(variant):
    if variant.startswith("swa"):
        local_src = os.path.join(REPO_ROOT, "transformers_repo", "src")
        if local_src not in sys.path:
            sys.path.insert(0, local_src)
    else:
        sys.path = [p for p in sys.path if "transformers_repo" not in os.path.abspath(p)]

    from transformers.models.gpt2 import GPT2Config, GPT2LMHeadModel
    return GPT2Config, GPT2LMHeadModel


def make_model(variant, pretrained=True, sliding_window=128, checkpoint_dir=None, dtype_str="bfloat16"):
    import torch
    GPT2Config, GPT2LMHeadModel = import_variant_classes(variant)
    dtype = torch.bfloat16 if dtype_str == "bfloat16" else torch.float32

    if checkpoint_dir is not None:
        model = GPT2LMHeadModel.from_pretrained(checkpoint_dir)
        if variant.startswith("swa") and sliding_window is not None:
            model.config.sliding_window = sliding_window
        return model.to(device="cuda", dtype=dtype)

    common_kwargs = dict(
        vocab_size=50257,
        n_positions=1024,
        n_embd=768,
        n_layer=12,
        n_head=12,
        resid_pdrop=0.1,
        embd_pdrop=0.1,
        attn_pdrop=0.1,
        use_cache=True,
    )
    if variant == "original_sdpa":
        cfg = GPT2Config(**common_kwargs, _attn_implementation="sdpa")
    elif variant == "original_eager":
        cfg = GPT2Config(**common_kwargs, _attn_implementation="eager")
    elif variant.startswith("swa"):
        cfg = GPT2Config(**common_kwargs, sliding_window=sliding_window)
    else:
        raise ValueError(variant)

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    if pretrained:
        model = GPT2LMHeadModel.from_pretrained("gpt2", config=cfg, local_files_only=True)
    else:
        model = GPT2LMHeadModel(cfg)

    return model.to(device="cuda", dtype=dtype)


def evaluate_blocks(model, blocks_tensor, batch_size=8, max_blocks=None):
    import torch
    import torch.nn.functional as F

    model.eval()
    if max_blocks is not None:
        blocks_tensor = blocks_tensor[:max_blocks]

    n_blocks, seq_len = blocks_tensor.shape
    total_nll = 0.0
    total_tokens = 0
    correct_top1 = 0
    correct_top5 = 0

    with torch.no_grad():
        for start in range(0, n_blocks, batch_size):
            batch = blocks_tensor[start : start + batch_size].cuda()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                outputs = model(input_ids=batch, use_cache=False)
                logits = outputs.logits

            # Standard causal LM shift
            shift_logits = logits[:, :-1, :].float().contiguous()
            shift_labels = batch[:, 1:].contiguous()

            loss_sum = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                reduction="sum",
            ).item()

            preds_top1 = shift_logits.argmax(dim=-1)
            preds_top5 = shift_logits.topk(5, dim=-1).indices

            total_nll += loss_sum
            total_tokens += shift_labels.numel()
            correct_top1 += (preds_top1 == shift_labels).sum().item()
            correct_top5 += (preds_top5 == shift_labels.unsqueeze(-1)).any(dim=-1).sum().item()

    mean_loss = total_nll / total_tokens
    ppl = math.exp(min(mean_loss, 20.0))
    bpt = mean_loss / math.log(2.0)
    top1_acc = (correct_top1 / total_tokens) * 100.0
    top5_acc = (correct_top5 / total_tokens) * 100.0

    return {
        "loss": float(mean_loss),
        "perplexity": float(ppl),
        "bits_per_token": float(bpt),
        "top1_acc_pct": float(top1_acc),
        "top5_acc_pct": float(top5_acc),
        "evaluated_tokens": int(total_tokens),
    }


def create_optimizer(model, lr=5e-4, weight_decay=0.05):
    import torch
    decay, no_decay = [], []
    for _, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() >= 2:
            decay.append(p)
        else:
            no_decay.append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.95),
        eps=1e-8,
    )


def run_quality_worker(variant, window, mode, steps, out_json):
    import torch
    val_blocks_by_len = torch.load(os.path.join(RESULTS_DIR, "val_eval_blocks.pt"), weights_only=False)

    if mode == "zeroshot_pretrained":
        model = make_model(variant, pretrained=True, sliding_window=window)
        rows = []
        for L in [128, 256, 512, 1024]:
            bs = 8 if L <= 256 else (4 if L == 512 else 2)
            res = evaluate_blocks(model, val_blocks_by_len[L], batch_size=bs)
            rows.append({
                "experiment": "zeroshot_pretrained_gpt2",
                "variant": variant,
                "window_size": window if variant.startswith("swa") else "full",
                "seq_len": L,
                **res,
            })
            print(f"[Q1 {variant} W={window} L={L}] loss={res['loss']:.4f}, ppl={res['perplexity']:.2f}, top1={res['top1_acc_pct']:.2f}%")
        with open(out_json, "w") as f:
            json.dump(rows, f, indent=2)
        return

    if mode == "final_model_eval":
        model = make_model("swa", checkpoint_dir=os.path.join(REPO_ROOT, "final_model"), sliding_window=window)
        rows = []
        for L in [128, 256, 512, 1024]:
            bs = 8 if L <= 256 else (4 if L == 512 else 2)
            res = evaluate_blocks(model, val_blocks_by_len[L], batch_size=bs)
            rows.append({
                "experiment": "final_model_25k_scratch",
                "variant": f"swa_{window}_25k_trained",
                "window_size": window,
                "seq_len": L,
                **res,
            })
            print(f"[final_model W={window} L={L}] loss={res['loss']:.4f}, ppl={res['perplexity']:.2f}, top1={res['top1_acc_pct']:.2f}%")
        with open(out_json, "w") as f:
            json.dump(rows, f, indent=2)
        return

    if mode in ("train_scratch", "finetune_pretrained"):
        is_pretrained = (mode == "finetune_pretrained")
        lr = 5e-5 if is_pretrained else 5e-4
        wd = 0.01 if is_pretrained else 0.05
        model = make_model(variant, pretrained=is_pretrained, sliding_window=window)

        train_ds = torch.load(os.path.join(REPO_ROOT, "data_cache", "train_dataset.pt"), weights_only=False)
        if hasattr(train_ds, "samples"):
            train_ds = train_ds.samples

        # Deterministic shuffled order identical across ALL variants
        rng = np.random.RandomState(42)
        perm = rng.permutation(len(train_ds))
        batch_size = 8
        grad_accum = 4

        optimizer = create_optimizer(model, lr=lr, weight_decay=wd)
        warmup = max(20, int(0.1 * steps))

        def lr_lambda(s):
            if s < warmup:
                return float(s + 1) / float(warmup)
            prog = float(s - warmup) / float(max(1, steps - warmup))
            return max(0.1, 0.5 * (1.0 + math.cos(math.pi * prog)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        val_256 = val_blocks_by_len[256]
        val_512 = val_blocks_by_len[512]
        eval_interval = 50
        traj_rows = []
        step_times_ms = []

        # Step 0 evaluation
        r256 = evaluate_blocks(model, val_256, batch_size=8, max_blocks=256)
        r512 = evaluate_blocks(model, val_512, batch_size=4, max_blocks=128)
        traj_rows.append({
            "experiment": mode,
            "variant": variant,
            "window_size": window if variant.startswith("swa") else "full",
            "step": 0,
            "train_loss": float("nan"),
            "val_loss_256": r256["loss"],
            "ppl_256": r256["perplexity"],
            "top1_256": r256["top1_acc_pct"],
            "val_loss_512": r512["loss"],
            "ppl_512": r512["perplexity"],
            "top1_512": r512["top1_acc_pct"],
            "elapsed_s": 0.0,
        })

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model.train()

        sample_cursor = 0
        t_total_start = time.perf_counter()

        for step in range(1, steps + 1):
            torch.cuda.synchronize()
            t_step0 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0

            for _ in range(grad_accum):
                batch_indices = [perm[(sample_cursor + k) % len(perm)] for k in range(batch_size)]
                sample_cursor += batch_size
                input_ids = torch.stack([train_ds[idx]["input_ids"] for idx in batch_indices]).cuda()
                attention_mask = torch.stack([train_ds[idx]["attention_mask"] for idx in batch_indices]).cuda()
                labels = torch.stack([train_ds[idx]["labels"] for idx in batch_indices]).cuda()

                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                    loss = out.loss / grad_accum
                loss.backward()
                step_loss += loss.item()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            torch.cuda.synchronize()
            t_step1 = time.perf_counter()

            # Exclude first 3 warmup steps from step latency stats
            if step > 3:
                step_times_ms.append((t_step1 - t_step0) * 1000.0)

            if step % eval_interval == 0 or step == steps:
                elapsed_s = time.perf_counter() - t_total_start
                r256 = evaluate_blocks(model, val_256, batch_size=8, max_blocks=256)
                r512 = evaluate_blocks(model, val_512, batch_size=4, max_blocks=128)
                model.train()
                traj_rows.append({
                    "experiment": mode,
                    "variant": variant,
                    "window_size": window if variant.startswith("swa") else "full",
                    "step": step,
                    "train_loss": float(step_loss),
                    "val_loss_256": r256["loss"],
                    "ppl_256": r256["perplexity"],
                    "top1_256": r256["top1_acc_pct"],
                    "val_loss_512": r512["loss"],
                    "ppl_512": r512["perplexity"],
                    "top1_512": r512["top1_acc_pct"],
                    "elapsed_s": float(elapsed_s),
                })
                print(
                    f"[{mode} | {variant} | Step {step:4d}/{steps}] "
                    f"train={step_loss:.4f} | val256={r256['loss']:.4f} (PPL={r256['perplexity']:.2f}) | "
                    f"val512={r512['loss']:.4f} (PPL={r512['perplexity']:.2f})"
                )

        total_train_s = time.perf_counter() - t_total_start
        peak_train_mem_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

        summary = {
            "experiment": mode,
            "variant": variant,
            "window_size": window if variant.startswith("swa") else "full",
            "steps": steps,
            "total_train_s": float(total_train_s),
            "step_time_ms_mean": float(np.mean(step_times_ms)),
            "step_time_ms_std": float(np.std(step_times_ms, ddof=1)),
            "peak_train_mem_mb": float(peak_train_mem_mb),
            "final_val_loss_256": traj_rows[-1]["val_loss_256"],
            "final_ppl_256": traj_rows[-1]["ppl_256"],
            "final_top1_256": traj_rows[-1]["top1_256"],
            "final_val_loss_512": traj_rows[-1]["val_loss_512"],
            "final_ppl_512": traj_rows[-1]["ppl_512"],
            "final_top1_512": traj_rows[-1]["top1_512"],
            "trajectory": traj_rows,
        }
        with open(out_json, "w") as f:
            json.dump(summary, f, indent=2)


def orchestrate_quality_eval(scratch_steps=500, finetune_steps=300, swa_only=False):
    os.makedirs(BENCH_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    build_validation_blocks()

    quality_rows = []
    # Q1: Zero-shot evaluation on identical pretrained OpenAI 'gpt2' checkpoint + 25k trained models
    q1_jobs = [
        ("original_sdpa", 0, "zeroshot_pretrained"),
        ("original_eager", 0, "zeroshot_pretrained"),
        ("swa_64", 64, "zeroshot_pretrained"),
        ("swa_128", 128, "zeroshot_pretrained"),
        ("swa_256", 256, "zeroshot_pretrained"),
        ("swa_512", 512, "zeroshot_pretrained"),
        ("swa_128_25k", 128, "final_model_eval"),
        ("swa_256_25k", 256, "final_model_eval"),
    ]
    for name, w, mode in q1_jobs:
        out_json = os.path.join(RESULTS_DIR, f"q1_{name}_{mode}.json")
        if swa_only and os.path.exists(out_json) and name != "swa_256_25k":
            with open(out_json) as f:
                quality_rows.extend(json.load(f))
            continue
        cmd = [
            sys.executable, os.path.abspath(__file__),
            "--worker", name, "--window", str(w), "--mode", mode, "--out", out_json,
        ]
        print(f"\n>>> Running Q1 quality worker: {name} ({mode})")
        subprocess.run(cmd, check=True)
        with open(out_json) as f:
            quality_rows.extend(json.load(f))

    pd.DataFrame(quality_rows).to_csv(os.path.join(BENCH_DIR, "quality_results.csv"), index=False)

    # Q2 & Q3: Controlled matched training (from scratch) and fine-tuning (from pretrained gpt2)
    train_jobs = [
        ("original_sdpa", 0, "train_scratch", scratch_steps),
        ("original_eager", 0, "train_scratch", scratch_steps),
        ("swa_128", 128, "train_scratch", scratch_steps),
        ("swa_256", 256, "train_scratch", scratch_steps),
        ("original_sdpa", 0, "finetune_pretrained", finetune_steps),
        ("original_eager", 0, "finetune_pretrained", finetune_steps),
        ("swa_128", 128, "finetune_pretrained", finetune_steps),
        ("swa_256", 256, "finetune_pretrained", finetune_steps),
    ]
    train_summaries = []
    train_trajectories = []
    for name, w, mode, steps in train_jobs:
        out_json = os.path.join(RESULTS_DIR, f"train_{name}_{mode}.json")
        if swa_only and not name.startswith("swa") and os.path.exists(out_json):
            with open(out_json) as f:
                res = json.load(f)
            train_trajectories.extend(res.pop("trajectory"))
            train_summaries.append(res)
            continue
        cmd = [
            sys.executable, os.path.abspath(__file__),
            "--worker", name, "--window", str(w), "--mode", mode, "--steps", str(steps), "--out", out_json,
        ]
        print(f"\n>>> Running training worker: {name} | {mode} ({steps} steps)")
        subprocess.run(cmd, check=True)
        with open(out_json) as f:
            res = json.load(f)
        train_trajectories.extend(res.pop("trajectory"))
        train_summaries.append(res)

    pd.DataFrame(train_trajectories).to_csv(os.path.join(BENCH_DIR, "training_results.csv"), index=False)
    with open(os.path.join(RESULTS_DIR, "training_summaries.json"), "w") as f:
        json.dump(train_summaries, f, indent=2)
    print("\n[Done] Quality & controlled training evaluations complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=str, default=None)
    parser.add_argument("--window", type=int, default=128)
    parser.add_argument("--mode", type=str, default="zeroshot_pretrained")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--scratch_steps", type=int, default=500)
    parser.add_argument("--finetune_steps", type=int, default=300)
    parser.add_argument("--swa_only", action="store_true", help="Reuse cached Original GPT-2 results and re-run updated SWA workers")
    args = parser.parse_args()

    if args.worker:
        run_quality_worker(args.worker, args.window, args.mode, args.steps, args.out)
    else:
        orchestrate_quality_eval(scratch_steps=args.scratch_steps, finetune_steps=args.finetune_steps, swa_only=args.swa_only)
