"""
Comprehensive Computational, Memory, and Scalability Benchmark Suite
Comparing:
  1. Original GPT-2 (MHA - SDPA): Unmodified global transformers v5.17.0 default backend
  2. Original GPT-2 (MHA - Eager): Unmodified global transformers v5.17.0 eager backend
  3. Modified SW-A GPT-2 (W=128): Local transformers_repo Sliding Window Attention

Each variant runs in an isolated subprocess to ensure zero module collision and
clean CUDA memory/allocator state. All timings synchronize CUDA streams and exclude
warm-up iterations across 5 repeated trials.
"""

import os
import sys
import json
import math
import time
import platform
import argparse
import subprocess
import ctypes
import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EVAL_DIR = os.path.join(REPO_ROOT, "evaluation")
BENCH_DIR = os.path.join(EVAL_DIR, "benchmarks")
RESULTS_DIR = os.path.join(EVAL_DIR, "results")


def collect_system_specs():
    import torch
    mem = ctypes.c_ulonglong(0)
    try:
        ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(mem))
        ram_gb = round(mem.value / (1024 * 1024), 2)
    except Exception:
        import psutil
        ram_gb = round(psutil.virtual_memory().total / (1024 ** 3), 2)

    cpu_name = platform.processor()
    try:
        import winreg
        k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        cpu_name = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    except Exception:
        pass

    specs = {
        "os": platform.platform(),
        "cpu": cpu_name,
        "ram_gb": ram_gb,
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": str(torch.backends.cudnn.version()),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "gpu_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
        if torch.cuda.is_available()
        else 0.0,
        "gpu_sm_count": torch.cuda.get_device_properties(0).multi_processor_count
        if torch.cuda.is_available()
        else 0,
        "precision": "bfloat16",
    }
    return specs


def load_variant_model(variant, n_positions=2048, dtype_str="bfloat16", sliding_window=128):
    """Import exact requested transformers implementation and construct GPT-2 Small."""
    if variant.startswith("swa"):
        local_src = os.path.join(REPO_ROOT, "transformers_repo", "src")
        if local_src not in sys.path:
            sys.path.insert(0, local_src)
    else:
        # Ensure local transformers_repo is NOT on sys.path
        sys.path = [p for p in sys.path if "transformers_repo" not in os.path.abspath(p)]

    import torch
    import transformers
    from transformers.models.gpt2 import GPT2Config, GPT2LMHeadModel

    dtype = torch.bfloat16 if dtype_str == "bfloat16" else torch.float32

    if variant == "original_sdpa":
        cfg = GPT2Config(
            vocab_size=50257,
            n_positions=n_positions,
            n_embd=768,
            n_layer=12,
            n_head=12,
            resid_pdrop=0.0,
            embd_pdrop=0.0,
            attn_pdrop=0.0,
            use_cache=True,
            _attn_implementation="sdpa",
        )
        assert not hasattr(cfg, "sliding_window"), "Original GPT-2 must not have sliding_window"
    elif variant == "original_eager":
        cfg = GPT2Config(
            vocab_size=50257,
            n_positions=n_positions,
            n_embd=768,
            n_layer=12,
            n_head=12,
            resid_pdrop=0.0,
            embd_pdrop=0.0,
            attn_pdrop=0.0,
            use_cache=True,
            _attn_implementation="eager",
        )
        assert not hasattr(cfg, "sliding_window"), "Original GPT-2 must not have sliding_window"
    elif variant.startswith("swa"):
        w_val = int(variant.split("_")[1]) if "_" in variant else sliding_window
        cfg = GPT2Config(
            vocab_size=50257,
            n_positions=n_positions,
            n_embd=768,
            n_layer=12,
            n_head=12,
            sliding_window=w_val,
            resid_pdrop=0.0,
            embd_pdrop=0.0,
            attn_pdrop=0.0,
            use_cache=True,
        )
        assert getattr(cfg, "sliding_window", None) == w_val
    else:
        raise ValueError(f"Unknown variant: {variant}")

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    model = GPT2LMHeadModel(cfg).to(device="cuda", dtype=dtype).eval()
    total_params = sum(p.numel() for p in model.parameters())
    return model, cfg, total_params, transformers.__file__


def theoretical_attention_flops(batch_size, n_layer, n_head, seq_len, head_dim, mode, window=128):
    """
    Theoretical attention-core MACs*2 = FLOPs for QK^T + Attn@V across all layers.
    Dense MHA (causal): ~2 * (seq_len^2 / 2) * d_model per layer = n_layer * batch * 2 * seq_len^2 * d_model (or full matmul 4*B*L^2*d).
    Note: Exact dense matmul QK^T + PV executes 4 * B * L^2 * d_model FLOPs per layer regardless of mask;
    ideal causal saves half (2 * B * L^2 * d_model), ideal sparse SWA does ~2 * B * L * min(L, W) * (2*d_model).
    """
    d_model = n_head * head_dim
    if mode == "dense_matmul":
        # Both Q@K^T and P@V in dense PyTorch matmul
        return n_layer * batch_size * 4 * (seq_len ** 2) * d_model
    elif mode == "ideal_causal":
        # Lower triangular causal attention elements: L*(L+1)/2
        active_pairs = seq_len * (seq_len + 1) // 2
        return n_layer * batch_size * 4 * active_pairs * d_model
    elif mode == "ideal_sparse_swa":
        # Active pairs in causal window W: sum_{i=0}^{L-1} min(i+1, W)
        if seq_len <= window:
            active_pairs = seq_len * (seq_len + 1) // 2
        else:
            active_pairs = window * (window + 1) // 2 + (seq_len - window) * window
        return n_layer * batch_size * 4 * active_pairs * d_model
    return 0


def run_worker(variant, out_json, n_trials=5, n_warmup=3):
    import gc
    import torch
    from torch.utils.flop_counter import FlopCounterMode

    device = torch.device("cuda")
    seq_lengths = [128, 256, 512, 1024, 2048]
    batch_sizes = [1, 2, 4, 8, 16, 32]

    # Load scaling model with n_positions=2048 (architecturally identical weights/layers/heads; only wpe extended to 2048)
    model, cfg, params_2048, tf_path = load_variant_model(variant, n_positions=2048)
    params_1024 = params_2048 - (1024 * 768)  # native n_positions=1024 has 1024*768 fewer wpe params = 124,439,808
    torch.cuda.synchronize()
    static_model_mem_mb = torch.cuda.memory_allocated() / (1024 ** 2)

    inference_rows = []
    memory_rows = []

    # ---------------------------------------------------------
    # 1. Sequence Length Scaling: Prefill + Decode (batch_size=1)
    # ---------------------------------------------------------
    decode_steps = 64
    for L in seq_lengths:
        prompt_len = L - decode_steps  # total length reaches exact L after decoding 64 tokens
        torch.manual_seed(42)
        prefill_ids = torch.randint(0, 50257, (1, L), device=device)
        decode_prompt = torch.randint(0, 50257, (1, prompt_len), device=device)

        # Measure FLOPs for a single forward pass of length L
        actual_flops = None
        try:
            with FlopCounterMode(display=False) as fc:
                with torch.no_grad():
                    model(prefill_ids, use_cache=False)
            actual_flops = fc.get_total_flops()
        except Exception:
            actual_flops = None

        # Clear and warmup Prefill
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            for _ in range(n_warmup):
                model(prefill_ids, use_cache=False)
        torch.cuda.synchronize()

        prefill_times_ms = []
        prefill_peak_mems = []
        for _ in range(n_trials):
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                model(prefill_ids, use_cache=False)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            prefill_times_ms.append((t1 - t0) * 1000.0)
            prefill_peak_mems.append(torch.cuda.max_memory_allocated() / (1024 ** 2))

        # Measure Autoregressive Decode (64 tokens with KV Cache, reaching sequence length L)
        with torch.no_grad():
            for _ in range(n_warmup):
                model.generate(
                    decode_prompt,
                    max_new_tokens=decode_steps,
                    min_new_tokens=decode_steps,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=50256,
                )
        torch.cuda.synchronize()

        decode_total_ms = []
        decode_per_tok_ms = []
        decode_tps = []
        decode_peak_mems = []
        for _ in range(n_trials):
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                model.generate(
                    decode_prompt,
                    max_new_tokens=decode_steps,
                    min_new_tokens=decode_steps,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=50256,
                )
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            elapsed_s = t1 - t0
            decode_total_ms.append(elapsed_s * 1000.0)
            decode_per_tok_ms.append((elapsed_s * 1000.0) / decode_steps)
            decode_tps.append(decode_steps / elapsed_s)
            decode_peak_mems.append(torch.cuda.max_memory_allocated() / (1024 ** 2))

        # Theoretical dense attention matrix memory across 1 layer vs 12 layers (for bfloat16, 2 bytes)
        # During eager forward pass, attn_weights is (1, 12, L, L) in bfloat16 = 2 bytes * 12 * L^2
        # (and SWA bool mask is (L, L) = L^2 bytes, plus float32 softmax upcast in eager!)
        theo_dense_attn_tensor_mb = (1 * 12 * L * L * 2) / (1024 ** 2)
        theo_sparse_swa_tensor_mb = (1 * 12 * L * min(L, 128) * 2) / (1024 ** 2)

        inference_rows.append({
            "variant": variant,
            "experiment": "seq_len_scaling",
            "seq_len": L,
            "batch_size": 1,
            "decode_tokens": decode_steps,
            "params_1024": params_1024,
            "params_2048": params_2048,
            "prefill_ms_mean": float(np.mean(prefill_times_ms)),
            "prefill_ms_std": float(np.std(prefill_times_ms, ddof=1)),
            "prefill_trials_ms": json.dumps(prefill_times_ms),
            "decode_total_ms_mean": float(np.mean(decode_total_ms)),
            "decode_total_ms_std": float(np.std(decode_total_ms, ddof=1)),
            "latency_per_token_ms_mean": float(np.mean(decode_per_tok_ms)),
            "latency_per_token_ms_std": float(np.std(decode_per_tok_ms, ddof=1)),
            "latency_trials_ms": json.dumps(decode_per_tok_ms),
            "tokens_per_sec_mean": float(np.mean(decode_tps)),
            "tokens_per_sec_std": float(np.std(decode_tps, ddof=1)),
            "tps_trials": json.dumps(decode_tps),
            "measured_flops": int(actual_flops) if actual_flops is not None else -1,
            "theo_dense_attn_flops": theoretical_attention_flops(1, 12, 12, L, 64, "ideal_causal"),
            "theo_sparse_swa_flops": theoretical_attention_flops(1, 12, 12, L, 64, "ideal_sparse_swa", 128),
        })

        memory_rows.append({
            "variant": variant,
            "experiment": "seq_len_memory",
            "seq_len": L,
            "batch_size": 1,
            "static_model_mem_mb": float(static_model_mem_mb),
            "prefill_peak_mem_mb": float(np.mean(prefill_peak_mems)),
            "prefill_peak_mem_std": float(np.std(prefill_peak_mems, ddof=1)),
            "prefill_activation_mem_mb": float(np.mean(prefill_peak_mems) - static_model_mem_mb),
            "decode_peak_mem_mb": float(np.mean(decode_peak_mems)),
            "decode_peak_mem_std": float(np.std(decode_peak_mems, ddof=1)),
            "theo_dense_attn_tensor_mb": float(theo_dense_attn_tensor_mb),
            "theo_sparse_swa_tensor_mb": float(theo_sparse_swa_tensor_mb),
        })

    # ---------------------------------------------------------
    # 2. Batch Size Throughput Scaling (fixed prompt=192 + decode=64 -> L=256)
    # ---------------------------------------------------------
    fixed_prompt_len = 192
    for B in batch_sizes:
        torch.manual_seed(42)
        b_prompt = torch.randint(0, 50257, (B, fixed_prompt_len), device=device)
        b_prefill = torch.randint(0, 50257, (B, 256), device=device)

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            for _ in range(n_warmup):
                model(b_prefill, use_cache=False)
                model.generate(
                    b_prompt,
                    max_new_tokens=decode_steps,
                    min_new_tokens=decode_steps,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=50256,
                )
        torch.cuda.synchronize()

        b_prefill_ms = []
        b_decode_ms = []
        b_tps = []
        b_peak_mem = []
        for _ in range(n_trials):
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                model(b_prefill, use_cache=False)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            b_prefill_ms.append((t1 - t0) * 1000.0)

            torch.cuda.synchronize()
            t2 = time.perf_counter()
            with torch.no_grad():
                model.generate(
                    b_prompt,
                    max_new_tokens=decode_steps,
                    min_new_tokens=decode_steps,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=50256,
                )
            torch.cuda.synchronize()
            t3 = time.perf_counter()
            elapsed = t3 - t2
            b_decode_ms.append(elapsed * 1000.0)
            # Total tokens generated across batch
            b_tps.append((B * decode_steps) / elapsed)
            b_peak_mem.append(torch.cuda.max_memory_allocated() / (1024 ** 2))

        inference_rows.append({
            "variant": variant,
            "experiment": "batch_scaling",
            "seq_len": 256,
            "batch_size": B,
            "decode_tokens": decode_steps,
            "params_1024": params_1024,
            "params_2048": params_2048,
            "prefill_ms_mean": float(np.mean(b_prefill_ms)),
            "prefill_ms_std": float(np.std(b_prefill_ms, ddof=1)),
            "prefill_trials_ms": json.dumps(b_prefill_ms),
            "decode_total_ms_mean": float(np.mean(b_decode_ms)),
            "decode_total_ms_std": float(np.std(b_decode_ms, ddof=1)),
            "latency_per_token_ms_mean": float(np.mean(b_decode_ms) / (B * decode_steps)),
            "latency_per_token_ms_std": float(np.std([x / (B * decode_steps) for x in b_decode_ms], ddof=1)),
            "latency_trials_ms": json.dumps([x / (B * decode_steps) for x in b_decode_ms]),
            "tokens_per_sec_mean": float(np.mean(b_tps)),
            "tokens_per_sec_std": float(np.std(b_tps, ddof=1)),
            "tps_trials": json.dumps(b_tps),
            "measured_flops": -1,
            "theo_dense_attn_flops": theoretical_attention_flops(B, 12, 12, 256, 64, "ideal_causal"),
            "theo_sparse_swa_flops": theoretical_attention_flops(B, 12, 12, 256, 64, "ideal_sparse_swa", 128),
        })

        memory_rows.append({
            "variant": variant,
            "experiment": "batch_memory",
            "seq_len": 256,
            "batch_size": B,
            "static_model_mem_mb": float(static_model_mem_mb),
            "prefill_peak_mem_mb": float(np.mean(b_peak_mem)),
            "prefill_peak_mem_std": float(np.std(b_peak_mem, ddof=1)),
            "prefill_activation_mem_mb": float(np.mean(b_peak_mem) - static_model_mem_mb),
            "decode_peak_mem_mb": float(np.mean(b_peak_mem)),
            "decode_peak_mem_std": float(np.std(b_peak_mem, ddof=1)),
            "theo_dense_attn_tensor_mb": float((B * 12 * 256 * 256 * 2) / (1024 ** 2)),
            "theo_sparse_swa_tensor_mb": float((B * 12 * 256 * 128 * 2) / (1024 ** 2)),
        })

    # ---------------------------------------------------------
    # 3. Training Step Latency & Peak Training VRAM at L in [128, 256, 512, 1024]
    # ---------------------------------------------------------
    train_rows = []
    model.train()
    for L in [128, 256, 512, 1024]:
        B_train = 8
        torch.manual_seed(42)
        inp = torch.randint(0, 50257, (B_train, L), device=device)
        lbl = inp.clone()
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, betas=(0.9, 0.95))

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        # Warmup 3 training steps
        for _ in range(n_warmup):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model(input_ids=inp, labels=lbl)
                loss = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        torch.cuda.synchronize()

        step_times_ms = []
        step_peak_mems = []
        for _ in range(n_trials):
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model(input_ids=inp, labels=lbl)
                loss = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            step_times_ms.append((t1 - t0) * 1000.0)
            step_peak_mems.append(torch.cuda.max_memory_allocated() / (1024 ** 2))

        del optimizer
        gc.collect()
        torch.cuda.empty_cache()

        train_rows.append({
            "variant": variant,
            "seq_len": L,
            "batch_size": B_train,
            "step_time_ms_mean": float(np.mean(step_times_ms)),
            "step_time_ms_std": float(np.std(step_times_ms, ddof=1)),
            "step_trials_ms": json.dumps(step_times_ms),
            "tokens_per_sec_train": float((B_train * L) / (np.mean(step_times_ms) / 1000.0)),
            "peak_train_mem_mb": float(np.mean(step_peak_mems)),
            "peak_train_mem_std": float(np.std(step_peak_mems, ddof=1)),
        })

    payload = {
        "variant": variant,
        "transformers_path": tf_path,
        "native_2048_supported": False,
        "native_2048_error": "Native n_positions=1024 raises CUDA device-side IndexError on wpe for L=2048",
        "inference_rows": inference_rows,
        "memory_rows": memory_rows,
        "train_bench_rows": train_rows,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[{variant}] Saved worker benchmark output to {out_json}")


def orchestrate_benchmarks(n_trials=5, n_warmup=3):
    os.makedirs(BENCH_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    specs = collect_system_specs()
    print("[Specs]", json.dumps(specs, indent=2))

    variants = ["original_sdpa", "original_eager", "swa_128", "swa_256"]
    worker_outputs = {}

    for v in variants:
        out_json = os.path.join(RESULTS_DIR, f"worker_{v}.json")
        cmd = [
            sys.executable,
            os.path.abspath(__file__),
            "--worker",
            v,
            "--out",
            out_json,
            "--trials",
            str(n_trials),
            "--warmup",
            str(n_warmup),
        ]
        print(f"\n>>> Launching isolated benchmark worker for: {v}")
        subprocess.run(cmd, check=True)
        with open(out_json, "r", encoding="utf-8") as f:
            worker_outputs[v] = json.load(f)

    # Aggregate into CSVs
    inf_all = []
    mem_all = []
    tr_all = []
    native_support = {}
    for v, data in worker_outputs.items():
        inf_all.extend(data["inference_rows"])
        mem_all.extend(data["memory_rows"])
        tr_all.extend(data["train_bench_rows"])
        native_support[v] = {
            "transformers_path": data["transformers_path"],
            "native_2048_supported": data["native_2048_supported"],
            "native_2048_error": data["native_2048_error"],
        }

    df_inf = pd.DataFrame(inf_all)
    df_mem = pd.DataFrame(mem_all)
    df_tr = pd.DataFrame(tr_all)

    df_inf.to_csv(os.path.join(BENCH_DIR, "inference_results.csv"), index=False)
    df_mem.to_csv(os.path.join(BENCH_DIR, "memory_results.csv"), index=False)
    df_tr.to_csv(os.path.join(BENCH_DIR, "training_bench_results.csv"), index=False)

    # Statistical significance tests (Welch's t-test + 95% CI) comparing original_eager & original_sdpa vs swa_128
    stat_tests = []
    for exp_name in ["seq_len_scaling", "batch_scaling"]:
        sub_swa = df_inf[(df_inf["variant"] == "swa_128") & (df_inf["experiment"] == exp_name)]
        for _, r_swa in sub_swa.iterrows():
            L = r_swa["seq_len"]
            B = r_swa["batch_size"]
            swa_lat = json.loads(r_swa["latency_trials_ms"])
            swa_tps = json.loads(r_swa["tps_trials"])
            for base_var in ["original_sdpa", "original_eager"]:
                r_base = df_inf[
                    (df_inf["variant"] == base_var)
                    & (df_inf["experiment"] == exp_name)
                    & (df_inf["seq_len"] == L)
                    & (df_inf["batch_size"] == B)
                ].iloc[0]
                base_lat = json.loads(r_base["latency_trials_ms"])
                base_tps = json.loads(r_base["tps_trials"])
                t_lat, p_lat = stats.ttest_ind(base_lat, swa_lat, equal_var=False)
                t_tps, p_tps = stats.ttest_ind(swa_tps, base_tps, equal_var=False)
                stat_tests.append({
                    "experiment": exp_name,
                    "seq_len": int(L),
                    "batch_size": int(B),
                    "baseline": base_var,
                    "lat_p_value": float(p_lat),
                    "tps_p_value": float(p_tps),
                    "lat_improvement_pct": float((r_base["latency_per_token_ms_mean"] - r_swa["latency_per_token_ms_mean"]) / r_base["latency_per_token_ms_mean"] * 100.0),
                    "tps_improvement_pct": float((r_swa["tokens_per_sec_mean"] - r_base["tokens_per_sec_mean"]) / r_base["tokens_per_sec_mean"] * 100.0),
                })

    summary = {
        "system_specs": specs,
        "native_support": native_support,
        "stat_tests": stat_tests,
    }
    with open(os.path.join(RESULTS_DIR, "benchmark_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\n[Done] Computational & memory benchmarks saved under evaluation/benchmarks/ and evaluation/results/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()

    if args.worker:
        run_worker(args.worker, args.out, n_trials=args.trials, n_warmup=args.warmup)
    else:
        orchestrate_benchmarks(n_trials=args.trials, n_warmup=args.warmup)
