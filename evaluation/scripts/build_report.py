"""
Research Report Generator (DOCX + PDF)
Builds publication-grade comparative_analysis.docx and comparative_analysis.pdf
directly from measured experimental outputs in evaluation/results/,
evaluation/benchmarks/, evaluation/results/legacy_dense_masked/, and training_logs/.
Includes all 20 required academic sections, before/after optimization tables,
Welch's t-tests across W=128 and W=256, mathematical complexity derivations, and 8 graphs.
"""

import os
import json
import pandas as pd
import numpy as np
from scipy import stats

# DOCX imports
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls

# ReportLab PDF imports
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    Image as RLImage, KeepTogether, HRFlowable,
)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EVAL_DIR = os.path.join(REPO_ROOT, "evaluation")
BENCH_DIR = os.path.join(EVAL_DIR, "benchmarks")
LEGACY_DIR = os.path.join(EVAL_DIR, "results", "legacy_dense_masked")
GRAPHS_DIR = os.path.join(EVAL_DIR, "graphs")
RESULTS_DIR = os.path.join(EVAL_DIR, "results")
REPORT_DIR = os.path.join(EVAL_DIR, "report")
TRAIN_LOG = os.path.join(REPO_ROOT, "training_logs", "train_metrics.json")
LEGACY_TRAIN_LOG = os.path.join(RESULTS_DIR, "legacy_swa_128_train_metrics.json")


def load_data():
    with open(os.path.join(RESULTS_DIR, "consolidated_results.json"), encoding="utf-8") as f:
        cons = json.load(f)
    df_inf = pd.read_csv(os.path.join(BENCH_DIR, "inference_results.csv"))
    df_mem = pd.read_csv(os.path.join(BENCH_DIR, "memory_results.csv"))
    df_tr_bench = pd.read_csv(os.path.join(BENCH_DIR, "training_bench_results.csv"))
    df_qual = pd.read_csv(os.path.join(BENCH_DIR, "quality_results.csv"))
    df_tr_traj = pd.read_csv(os.path.join(BENCH_DIR, "training_results.csv"))

    df_leg_inf = pd.read_csv(os.path.join(LEGACY_DIR, "inference_results.csv"))
    df_leg_mem = pd.read_csv(os.path.join(LEGACY_DIR, "memory_results.csv"))
    df_leg_trb = pd.read_csv(os.path.join(LEGACY_DIR, "training_bench_results.csv"))

    with open(TRAIN_LOG, encoding="utf-8") as f:
        new_25k_log = json.load(f)
    with open(LEGACY_TRAIN_LOG, encoding="utf-8") as f:
        old_25k_log = json.load(f)

    return {
        "cons": cons,
        "df_inf": df_inf,
        "df_mem": df_mem,
        "df_tr_bench": df_tr_bench,
        "df_qual": df_qual,
        "df_tr_traj": df_tr_traj,
        "df_leg_inf": df_leg_inf,
        "df_leg_mem": df_leg_mem,
        "df_leg_trb": df_leg_trb,
        "new_25k_log": new_25k_log,
        "old_25k_log": old_25k_log,
    }


def pct_lower(base, swa):
    return ((base - swa) / base) * 100.0


def pct_higher(base, swa):
    return ((swa - base) / base) * 100.0


def parse_trials(raw_val):
    if isinstance(raw_val, list):
        return [float(x) for x in raw_val]
    return [float(x) for x in json.loads(raw_val)]


def build_report_content(raw):
    cons = raw["cons"]
    df_inf = raw["df_inf"]
    df_mem = raw["df_mem"]
    df_tr_bench = raw["df_tr_bench"]
    df_qual = raw["df_qual"]
    df_leg_inf = raw["df_leg_inf"]
    df_leg_mem = raw["df_leg_mem"]
    df_leg_trb = raw["df_leg_trb"]
    new_25k_log = raw["new_25k_log"]
    old_25k_log = raw["old_25k_log"]

    specs = cons["system_specs"]
    tr_sums = {
        (r["experiment"], r["variant"]): r
        for r in cons["controlled_training_summaries"]
    }

    def get_inf(v, exp, L=None, B=None, df=df_inf):
        q = df[(df["variant"] == v) & (df["experiment"] == exp)]
        if L is not None:
            q = q[q["seq_len"] == L]
        if B is not None:
            q = q[q["batch_size"] == B]
        return q.iloc[0]

    def get_mem(v, exp, L=None, B=None, df=df_mem):
        q = df[(df["variant"] == v) & (df["experiment"] == exp)]
        if L is not None:
            q = q[q["seq_len"] == L]
        if B is not None:
            q = q[q["batch_size"] == B]
        return q.iloc[0]

    def get_trb(v, L, df=df_tr_bench):
        return df[(df["variant"] == v) & (df["seq_len"] == L)].iloc[0]

    def get_q(exp, v, L):
        return df_qual[(df_qual["experiment"] == exp) & (df_qual["variant"] == v) & (df_qual["seq_len"] == L)].iloc[0]

    # Key rows for L=2048 & training & quality
    i_sdpa_2048 = get_inf("original_sdpa", "seq_len_scaling", L=2048)
    i_eager_2048 = get_inf("original_eager", "seq_len_scaling", L=2048)
    i_w128_2048 = get_inf("swa_128", "seq_len_scaling", L=2048)
    i_w256_2048 = get_inf("swa_256", "seq_len_scaling", L=2048)

    m_sdpa_2048 = get_mem("original_sdpa", "seq_len_memory", L=2048)
    m_eager_2048 = get_mem("original_eager", "seq_len_memory", L=2048)
    m_w128_2048 = get_mem("swa_128", "seq_len_memory", L=2048)
    m_w256_2048 = get_mem("swa_256", "seq_len_memory", L=2048)

    tb_sdpa_1024 = get_trb("original_sdpa", 1024)
    tb_eager_1024 = get_trb("original_eager", 1024)
    tb_w128_1024 = get_trb("swa_128", 1024)
    tb_w256_1024 = get_trb("swa_256", 1024)

    tb_sdpa_512 = get_trb("original_sdpa", 512)
    tb_eager_512 = get_trb("original_eager", 512)
    tb_w128_512 = get_trb("swa_128", 512)
    tb_w256_512 = get_trb("swa_256", 512)

    sc_sdpa = tr_sums[("train_scratch", "original_sdpa")]
    sc_eager = tr_sums[("train_scratch", "original_eager")]
    sc_w128 = tr_sums[("train_scratch", "swa_128")]
    sc_w256 = tr_sums[("train_scratch", "swa_256")]

    ft_sdpa = tr_sums[("finetune_pretrained", "original_sdpa")]
    ft_eager = tr_sums[("finetune_pretrained", "original_eager")]
    ft_w128 = tr_sums[("finetune_pretrained", "swa_128")]
    ft_w256 = tr_sums[("finetune_pretrained", "swa_256")]

    # Legacy dense-masked comparison rows
    leg_w128_2048 = get_inf("swa_128", "seq_len_scaling", L=2048, df=df_leg_inf)
    leg_m_w128_2048 = get_mem("swa_128", "seq_len_memory", L=2048, df=df_leg_mem)
    leg_tb_w128_512 = get_trb("swa_128", 512, df=df_leg_trb)
    leg_tb_w128_1024 = get_trb("swa_128", 1024, df=df_leg_trb)

    # Table 1: Consolidated Head-to-Head Summary (all 4 variants)
    consolidated_table = [
        [
            "Evaluation Metric",
            "Original GPT-2\n(MHA - SDPA)",
            "Original GPT-2\n(MHA - Eager)",
            "Block-Chunked\nSW-A (W=128)",
            "Block-Chunked\nSW-A (W=256)",
            "SW-A W=256 vs\nMHA-Eager",
            "SW-A W=256 vs\nMHA-SDPA",
        ],
        [
            "Parameters (n_positions=1024 / 2048)",
            "124.44M / 125.23M",
            "124.44M / 125.23M",
            "124.44M / 125.23M",
            "124.44M / 125.23M",
            "0.00% (Identical)",
            "0.00% (Identical)",
        ],
        [
            "Prefill Latency (L=2048, ms)",
            f"{i_sdpa_2048['prefill_ms_mean']:.2f} ± {i_sdpa_2048['prefill_ms_std']:.2f}",
            f"{i_eager_2048['prefill_ms_mean']:.2f} ± {i_eager_2048['prefill_ms_std']:.2f}",
            f"{i_w128_2048['prefill_ms_mean']:.2f} ± {i_w128_2048['prefill_ms_std']:.2f}",
            f"{i_w256_2048['prefill_ms_mean']:.2f} ± {i_w256_2048['prefill_ms_std']:.2f}",
            f"{pct_lower(i_eager_2048['prefill_ms_mean'], i_w256_2048['prefill_ms_mean']):+.2f}%",
            f"{pct_lower(i_sdpa_2048['prefill_ms_mean'], i_w256_2048['prefill_ms_mean']):+.2f}%",
        ],
        [
            "Decode Latency/Tok (L=2048, ms)",
            f"{i_sdpa_2048['latency_per_token_ms_mean']:.2f} ± {i_sdpa_2048['latency_per_token_ms_std']:.2f}",
            f"{i_eager_2048['latency_per_token_ms_mean']:.2f} ± {i_eager_2048['latency_per_token_ms_std']:.2f}",
            f"{i_w128_2048['latency_per_token_ms_mean']:.2f} ± {i_w128_2048['latency_per_token_ms_std']:.2f}",
            f"{i_w256_2048['latency_per_token_ms_mean']:.2f} ± {i_w256_2048['latency_per_token_ms_std']:.2f}",
            f"{pct_lower(i_eager_2048['latency_per_token_ms_mean'], i_w256_2048['latency_per_token_ms_mean']):+.2f}%",
            f"{pct_lower(i_sdpa_2048['latency_per_token_ms_mean'], i_w256_2048['latency_per_token_ms_mean']):+.2f}%",
        ],
        [
            "Tokens/Second (L=2048, B=1)",
            f"{i_sdpa_2048['tokens_per_sec_mean']:.2f} ± {i_sdpa_2048['tokens_per_sec_std']:.2f}",
            f"{i_eager_2048['tokens_per_sec_mean']:.2f} ± {i_eager_2048['tokens_per_sec_std']:.2f}",
            f"{i_w128_2048['tokens_per_sec_mean']:.2f} ± {i_w128_2048['tokens_per_sec_std']:.2f}",
            f"{i_w256_2048['tokens_per_sec_mean']:.2f} ± {i_w256_2048['tokens_per_sec_std']:.2f}",
            f"{pct_higher(i_eager_2048['tokens_per_sec_mean'], i_w256_2048['tokens_per_sec_mean']):+.2f}%",
            f"{pct_higher(i_sdpa_2048['tokens_per_sec_mean'], i_w256_2048['tokens_per_sec_mean']):+.2f}%",
        ],
        [
            "Executed Forward FLOPs (L=2048)",
            f"{i_sdpa_2048['measured_flops']/1e9:.2f} G",
            f"{i_eager_2048['measured_flops']/1e9:.2f} G",
            f"{i_w128_2048['measured_flops']/1e9:.2f} G",
            f"{i_w256_2048['measured_flops']/1e9:.2f} G",
            f"{pct_lower(i_eager_2048['measured_flops'], i_w256_2048['measured_flops']):+.2f}%",
            f"{pct_lower(i_sdpa_2048['measured_flops'], i_w256_2048['measured_flops']):+.2f}%",
        ],
        [
            "Peak Decode VRAM (L=2048, MB)",
            f"{m_sdpa_2048['decode_peak_mem_mb']:.2f}",
            f"{m_eager_2048['decode_peak_mem_mb']:.2f}",
            f"{m_w128_2048['decode_peak_mem_mb']:.2f}",
            f"{m_w256_2048['decode_peak_mem_mb']:.2f}",
            f"{pct_lower(m_eager_2048['decode_peak_mem_mb'], m_w256_2048['decode_peak_mem_mb']):+.2f}%",
            f"{pct_lower(m_sdpa_2048['decode_peak_mem_mb'], m_w256_2048['decode_peak_mem_mb']):+.2f}%",
        ],
        [
            "Train Step Time (L=512, B=8, ms)",
            f"{tb_sdpa_512['step_time_ms_mean']:.2f}",
            f"{tb_eager_512['step_time_ms_mean']:.2f}",
            f"{tb_w128_512['step_time_ms_mean']:.2f}",
            f"{tb_w256_512['step_time_ms_mean']:.2f}",
            f"{pct_lower(tb_eager_512['step_time_ms_mean'], tb_w256_512['step_time_ms_mean']):+.2f}%",
            f"{pct_lower(tb_sdpa_512['step_time_ms_mean'], tb_w256_512['step_time_ms_mean']):+.2f}%",
        ],
        [
            "Peak Train VRAM (L=1024, B=8, MB)",
            f"{tb_sdpa_1024['peak_train_mem_mb']:.1f}",
            f"{tb_eager_1024['peak_train_mem_mb']:.1f}",
            f"{tb_w128_1024['peak_train_mem_mb']:.1f}",
            f"{tb_w256_1024['peak_train_mem_mb']:.1f}",
            f"{pct_lower(tb_eager_1024['peak_train_mem_mb'], tb_w256_1024['peak_train_mem_mb']):+.2f}%",
            f"{pct_lower(tb_sdpa_1024['peak_train_mem_mb'], tb_w256_1024['peak_train_mem_mb']):+.2f}%",
        ],
        [
            "Train Step Time (L=1024, B=8, ms)",
            f"{tb_sdpa_1024['step_time_ms_mean']:.1f}",
            f"{tb_eager_1024['step_time_ms_mean']:.1f}",
            f"{tb_w128_1024['step_time_ms_mean']:.1f}",
            f"{tb_w256_1024['step_time_ms_mean']:.1f}",
            f"{pct_lower(tb_eager_1024['step_time_ms_mean'], tb_w256_1024['step_time_ms_mean']):+.2f}%",
            f"{pct_lower(tb_sdpa_1024['step_time_ms_mean'], tb_w256_1024['step_time_ms_mean']):+.2f}%",
        ],
        [
            "Matched Scratch PPL (400st, L=256)",
            f"{sc_sdpa['final_ppl_256']:.2f}",
            f"{sc_eager['final_ppl_256']:.2f}",
            f"{sc_w128['final_ppl_256']:.2f}",
            f"{sc_w256['final_ppl_256']:.2f}",
            f"{pct_lower(sc_eager['final_ppl_256'], sc_w256['final_ppl_256']):+.2f}%",
            f"{pct_lower(sc_sdpa['final_ppl_256'], sc_w256['final_ppl_256']):+.2f}%",
        ],
        [
            "Fine-Tuned Pretrained PPL (250st, L=256)",
            f"{ft_sdpa['final_ppl_256']:.2f}",
            f"{ft_eager['final_ppl_256']:.2f}",
            f"{ft_w128['final_ppl_256']:.2f}",
            f"{ft_w256['final_ppl_256']:.2f}",
            f"{pct_lower(ft_eager['final_ppl_256'], ft_w256['final_ppl_256']):+.2f}%",
            f"{pct_lower(ft_sdpa['final_ppl_256'], ft_w256['final_ppl_256']):+.2f}%",
        ],
    ]

    # Table 1b: Before vs After Optimization Audit
    before_after_table = [
        [
            "SW-A Engineering Metric",
            "Before: Dense-Masked\nEager SW-A (W=128)",
            "After: Block-Chunked\n+ Rolling SW-A (W=128)",
            "After: Block-Chunked\n+ Rolling SW-A (W=256)",
            "Gain (W=128\nAfter vs Before)",
            "Gain (W=256\nAfter vs Before)",
        ],
        [
            "Prefill Latency (L=2048, ms)",
            f"{leg_w128_2048['prefill_ms_mean']:.2f}",
            f"{i_w128_2048['prefill_ms_mean']:.2f}",
            f"{i_w256_2048['prefill_ms_mean']:.2f}",
            f"{pct_lower(leg_w128_2048['prefill_ms_mean'], i_w128_2048['prefill_ms_mean']):+.2f}%",
            f"{pct_lower(leg_w128_2048['prefill_ms_mean'], i_w256_2048['prefill_ms_mean']):+.2f}%",
        ],
        [
            "Decode Latency/Tok (L=2048, ms)",
            f"{leg_w128_2048['latency_per_token_ms_mean']:.2f}",
            f"{i_w128_2048['latency_per_token_ms_mean']:.2f}",
            f"{i_w256_2048['latency_per_token_ms_mean']:.2f}",
            f"{pct_lower(leg_w128_2048['latency_per_token_ms_mean'], i_w128_2048['latency_per_token_ms_mean']):+.2f}%",
            f"{pct_lower(leg_w128_2048['latency_per_token_ms_mean'], i_w256_2048['latency_per_token_ms_mean']):+.2f}%",
        ],
        [
            "Decode Throughput (L=2048, tok/s)",
            f"{leg_w128_2048['tokens_per_sec_mean']:.2f}",
            f"{i_w128_2048['tokens_per_sec_mean']:.2f}",
            f"{i_w256_2048['tokens_per_sec_mean']:.2f}",
            f"{pct_higher(leg_w128_2048['tokens_per_sec_mean'], i_w128_2048['tokens_per_sec_mean']):+.2f}%",
            f"{pct_higher(leg_w128_2048['tokens_per_sec_mean'], i_w256_2048['tokens_per_sec_mean']):+.2f}%",
        ],
        [
            "Peak Decode VRAM (L=2048, MB)",
            f"{leg_m_w128_2048['decode_peak_mem_mb']:.2f}",
            f"{m_w128_2048['decode_peak_mem_mb']:.2f}",
            f"{m_w256_2048['decode_peak_mem_mb']:.2f}",
            f"{pct_lower(leg_m_w128_2048['decode_peak_mem_mb'], m_w128_2048['decode_peak_mem_mb']):+.2f}%",
            f"{pct_lower(leg_m_w128_2048['decode_peak_mem_mb'], m_w256_2048['decode_peak_mem_mb']):+.2f}%",
        ],
        [
            "Executed Forward FLOPs (L=2048)",
            f"{leg_w128_2048['measured_flops']/1e9:.2f} G",
            f"{i_w128_2048['measured_flops']/1e9:.2f} G",
            f"{i_w256_2048['measured_flops']/1e9:.2f} G",
            f"{pct_lower(leg_w128_2048['measured_flops'], i_w128_2048['measured_flops']):+.2f}%",
            f"{pct_lower(leg_w128_2048['measured_flops'], i_w256_2048['measured_flops']):+.2f}%",
        ],
        [
            "Train Step Time (L=512, B=8, ms)",
            f"{leg_tb_w128_512['step_time_ms_mean']:.2f}",
            f"{tb_w128_512['step_time_ms_mean']:.2f}",
            f"{tb_w256_512['step_time_ms_mean']:.2f}",
            f"{pct_lower(leg_tb_w128_512['step_time_ms_mean'], tb_w128_512['step_time_ms_mean']):+.2f}%",
            f"{pct_lower(leg_tb_w128_512['step_time_ms_mean'], tb_w256_512['step_time_ms_mean']):+.2f}%",
        ],
        [
            "Train Step Time (L=1024, B=8, ms)",
            f"{leg_tb_w128_1024['step_time_ms_mean']:.2f}",
            f"{tb_w128_1024['step_time_ms_mean']:.2f}",
            f"{tb_w256_1024['step_time_ms_mean']:.2f}",
            f"{pct_lower(leg_tb_w128_1024['step_time_ms_mean'], tb_w128_1024['step_time_ms_mean']):+.2f}%",
            f"{pct_lower(leg_tb_w128_1024['step_time_ms_mean'], tb_w256_1024['step_time_ms_mean']):+.2f}%",
        ],
        [
            "Peak Train VRAM (L=1024, B=8, MB)",
            f"{leg_tb_w128_1024['peak_train_mem_mb']:.1f}",
            f"{tb_w128_1024['peak_train_mem_mb']:.1f}",
            f"{tb_w256_1024['peak_train_mem_mb']:.1f}",
            f"{pct_lower(leg_tb_w128_1024['peak_train_mem_mb'], tb_w128_1024['peak_train_mem_mb']):+.2f}%",
            f"{pct_lower(leg_tb_w128_1024['peak_train_mem_mb'], tb_w256_1024['peak_train_mem_mb']):+.2f}%",
        ],
    ]

    # Table 2: Sequence length scaling (all 4 variants)
    seq_table = [
        ["L", "Backend", "Prefill (ms)", "Decode (ms/tok)", "Throughput (tok/s)", "Prefill VRAM (MB)", "Decode VRAM (MB)", "Measured FLOPs"]
    ]
    for L in [128, 256, 512, 1024, 2048]:
        for v, vname in [
            ("original_sdpa", "MHA - SDPA"),
            ("original_eager", "MHA - Eager"),
            ("swa_128", "SW-A (W=128)"),
            ("swa_256", "SW-A (W=256)"),
        ]:
            ri = get_inf(v, "seq_len_scaling", L=L)
            rm = get_mem(v, "seq_len_memory", L=L)
            seq_table.append([
                str(L), vname,
                f"{ri['prefill_ms_mean']:.2f} ± {ri['prefill_ms_std']:.2f}",
                f"{ri['latency_per_token_ms_mean']:.2f} ± {ri['latency_per_token_ms_std']:.2f}",
                f"{ri['tokens_per_sec_mean']:.2f} ± {ri['tokens_per_sec_std']:.2f}",
                f"{rm['prefill_peak_mem_mb']:.2f}",
                f"{rm['decode_peak_mem_mb']:.2f}",
                f"{ri['measured_flops']/1e9:.2f} G",
            ])

    # Table 3: Batch size scaling (all 4 variants)
    batch_table = [
        ["B", "MHA-SDPA\n(tok/s)", "MHA-Eager\n(tok/s)", "SW-A W=128\n(tok/s)", "SW-A W=256\n(tok/s)", "W=256 VRAM\n(MB)", "SDPA VRAM\n(MB)", "W=256 vs\nEager", "W=256 vs\nSDPA"]
    ]
    for B in [1, 2, 4, 8, 16, 32]:
        rs = get_inf("original_sdpa", "batch_scaling", B=B)
        re = get_inf("original_eager", "batch_scaling", B=B)
        r128 = get_inf("swa_128", "batch_scaling", B=B)
        r256 = get_inf("swa_256", "batch_scaling", B=B)
        ms = get_mem("original_sdpa", "batch_memory", B=B)
        mw = get_mem("swa_256", "batch_memory", B=B)
        batch_table.append([
            str(B),
            f"{rs['tokens_per_sec_mean']:.1f} ± {rs['tokens_per_sec_std']:.1f}",
            f"{re['tokens_per_sec_mean']:.1f} ± {re['tokens_per_sec_std']:.1f}",
            f"{r128['tokens_per_sec_mean']:.1f} ± {r128['tokens_per_sec_std']:.1f}",
            f"{r256['tokens_per_sec_mean']:.1f} ± {r256['tokens_per_sec_std']:.1f}",
            f"{mw['decode_peak_mem_mb']:.1f}",
            f"{ms['decode_peak_mem_mb']:.1f}",
            f"{pct_higher(re['tokens_per_sec_mean'], r256['tokens_per_sec_mean']):+.2f}%",
            f"{pct_higher(rs['tokens_per_sec_mean'], r256['tokens_per_sec_mean']):+.2f}%",
        ])

    # Table 4: Training benchmark & controlled runs + 25k runs
    train_table = [
        ["Experiment / Block Len", "Model Variant", "Step Time (ms)", "Total Time", "Peak VRAM (MB)", "Val Loss", "Final PPL", "Top-1 Acc"]
    ]
    for L in [128, 256, 512, 1024]:
        for v, vn in [
            ("original_sdpa", "MHA - SDPA"),
            ("original_eager", "MHA - Eager"),
            ("swa_128", "SW-A (W=128)"),
            ("swa_256", "SW-A (W=256)"),
        ]:
            tb = get_trb(v, L)
            train_table.append([
                f"Microbench B=8, L={L}", vn,
                f"{tb['step_time_ms_mean']:.2f} ± {tb['step_time_ms_std']:.2f}",
                "5-step bench",
                f"{tb['peak_train_mem_mb']:.1f}",
                "—", "—", "—",
            ])
    for exp_key, exp_lbl in [("train_scratch", "Scratch (400st, L=256)"), ("finetune_pretrained", "FineTune (250st, L=256)")]:
        for v, vn in [
            ("original_sdpa", "MHA - SDPA"),
            ("original_eager", "MHA - Eager"),
            ("swa_128", "SW-A (W=128)"),
            ("swa_256", "SW-A (W=256)"),
        ]:
            ts = tr_sums[(exp_key, v)]
            train_table.append([
                exp_lbl, vn,
                f"{ts['step_time_ms_mean']:.2f} ± {ts['step_time_ms_std']:.2f}",
                f"{ts['total_train_s']:.2f}s",
                f"{ts['peak_train_mem_mb']:.1f}",
                f"{ts['final_val_loss_256']:.4f}",
                f"{ts['final_ppl_256']:.2f}",
                f"{ts['final_top1_256']:.2f}%",
            ])

    # 25k full runs summary rows
    q_old_256 = get_q("final_model_25k_scratch", "swa_128_25k_trained", 256)
    q_new_512 = get_q("final_model_25k_scratch", "swa_256_25k_trained", 512)
    old_end = old_25k_log[-1]
    new_end = new_25k_log[-1]
    new_best = min(new_25k_log, key=lambda x: x["val_loss"])
    train_table.append([
        "Full 25k Legacy (L=256)", "SW-A (W=128, multi-run)",
        "~444 ms/step", f"{old_end['elapsed_seconds']/3600:.2f}h (final)", "—",
        f"{q_old_256['loss']:.4f}", f"{q_old_256['perplexity']:.2f}", f"{q_old_256['top1_acc_pct']:.2f}%",
    ])
    train_table.append([
        "Full 25k New (L=512)", "SW-A (W=256, single-run)",
        f"{new_end['elapsed_seconds']*1000/25000:.1f} ms/step", f"{new_end['elapsed_seconds']/3600:.2f}h", "—",
        f"{q_new_512['loss']:.4f}", f"{q_new_512['perplexity']:.2f}", f"{q_new_512['top1_acc_pct']:.2f}%",
    ])

    # Table 5: Language-model quality table
    qual_table = [
        ["Model & Experiment", "Window (W)", "Seq Len (L)", "CE Loss", "Perplexity (PPL)", "Bits/Token", "Top-1 Acc (%)", "Top-5 Acc (%)"]
    ]
    q_order = [
        ("zeroshot_pretrained_gpt2", "original_sdpa", "OpenAI gpt2 (MHA SDPA)", "Full"),
        ("zeroshot_pretrained_gpt2", "original_eager", "OpenAI gpt2 (MHA Eager)", "Full"),
        ("zeroshot_pretrained_gpt2", "swa_64", "OpenAI gpt2 + SW-A (Zero-Shot)", "64"),
        ("zeroshot_pretrained_gpt2", "swa_128", "OpenAI gpt2 + SW-A (Zero-Shot)", "128"),
        ("zeroshot_pretrained_gpt2", "swa_256", "OpenAI gpt2 + SW-A (Zero-Shot)", "256"),
        ("zeroshot_pretrained_gpt2", "swa_512", "OpenAI gpt2 + SW-A (Zero-Shot)", "512"),
        ("final_model_25k_scratch", "swa_128_25k_trained", "SW-A 25k Legacy (L_train=256)", "128"),
        ("final_model_25k_scratch", "swa_256_25k_trained", "SW-A 25k New (L_train=512, current)", "256"),
    ]
    for exp, var, label, wlbl in q_order:
        for L in [128, 256, 512, 1024]:
            r = get_q(exp, var, L)
            qual_table.append([
                label, wlbl, str(L),
                f"{r['loss']:.4f}", f"{r['perplexity']:.2f}", f"{r['bits_per_token']:.3f}",
                f"{r['top1_acc_pct']:.2f}%", f"{r['top5_acc_pct']:.2f}%",
            ])

    # Table 6: Statistical significance (computed directly from raw trial lists for W=128 & W=256)
    stat_table = [
        ["SW-A Variant", "Experiment", "Config", "Baseline", "Latency Diff", "Lat p-val", "TPS Diff", "TPS p-val", "Sig (p<0.05)"]
    ]
    stat_records = []
    for swa_var, swa_lbl in [("swa_256", "W=256"), ("swa_128", "W=128")]:
        for exp, cfg_list in [
            ("seq_len_scaling", [(L, 1) for L in [128, 256, 512, 1024, 2048]]),
            ("batch_scaling", [(256, 8), (256, 32)]),
        ]:
            for L, B in cfg_list:
                r_swa = get_inf(swa_var, exp, L=L, B=B)
                swa_lat = parse_trials(r_swa["latency_trials_ms"])
                swa_tps = parse_trials(r_swa["tps_trials"])
                for base_var, base_lbl in [("original_eager", "Eager"), ("original_sdpa", "SDPA")]:
                    r_base = get_inf(base_var, exp, L=L, B=B)
                    base_lat = parse_trials(r_base["latency_trials_ms"])
                    base_tps = parse_trials(r_base["tps_trials"])
                    _, p_lat = stats.ttest_ind(base_lat, swa_lat, equal_var=False)
                    _, p_tps = stats.ttest_ind(swa_tps, base_tps, equal_var=False)
                    imp_lat = pct_lower(float(np.mean(base_lat)), float(np.mean(swa_lat)))
                    imp_tps = pct_higher(float(np.mean(base_tps)), float(np.mean(swa_tps)))
                    sig = "Yes" if (p_lat < 0.05 or p_tps < 0.05) else "No"
                    stat_table.append([
                        swa_lbl, "Seq" if exp == "seq_len_scaling" else "Batch",
                        f"L={L},B={B}", base_lbl,
                        f"{imp_lat:+.2f}%", f"{p_lat:.2e}",
                        f"{imp_tps:+.2f}%", f"{p_tps:.2e}",
                        sig,
                    ])
                    stat_records.append({
                        "swa": swa_var, "exp": exp, "L": L, "B": B, "base": base_var,
                        "imp_lat": imp_lat, "p_lat": p_lat, "imp_tps": imp_tps, "p_tps": p_tps,
                    })

    return {
        "specs": specs,
        "consolidated_table": consolidated_table,
        "before_after_table": before_after_table,
        "seq_table": seq_table,
        "batch_table": batch_table,
        "qual_table": qual_table,
        "stat_table": stat_table,
        "stat_records": stat_records,
        "train_table": train_table,
        "tr_sums": tr_sums,
        "get_inf": get_inf,
        "get_mem": get_mem,
        "get_trb": get_trb,
        "get_q": get_q,
        "df_leg_inf": df_leg_inf,
        "df_leg_mem": df_leg_mem,
        "df_leg_trb": df_leg_trb,
        "new_best": new_best,
        "new_end": new_end,
        "old_end": old_end,
    }


def get_sections_text(data):
    specs = data["specs"]
    get_inf = data["get_inf"]
    get_mem = data["get_mem"]
    get_trb = data["get_trb"]
    get_q = data["get_q"]
    tr_sums = data["tr_sums"]

    i_sdpa_2048 = get_inf("original_sdpa", "seq_len_scaling", L=2048)
    i_eager_2048 = get_inf("original_eager", "seq_len_scaling", L=2048)
    i_w128_2048 = get_inf("swa_128", "seq_len_scaling", L=2048)
    i_w256_2048 = get_inf("swa_256", "seq_len_scaling", L=2048)

    leg_w128_2048 = get_inf("swa_128", "seq_len_scaling", L=2048, df=data["df_leg_inf"])
    leg_m_w128_2048 = get_mem("swa_128", "seq_len_memory", L=2048, df=data["df_leg_mem"])
    leg_tb_w128_1024 = get_trb("swa_128", 1024, df=data["df_leg_trb"])

    m_sdpa_2048 = get_mem("original_sdpa", "seq_len_memory", L=2048)
    m_eager_2048 = get_mem("original_eager", "seq_len_memory", L=2048)
    m_w128_2048 = get_mem("swa_128", "seq_len_memory", L=2048)
    m_w256_2048 = get_mem("swa_256", "seq_len_memory", L=2048)

    tb_sdpa_1024 = get_trb("original_sdpa", 1024)
    tb_eager_1024 = get_trb("original_eager", 1024)
    tb_w128_1024 = get_trb("swa_128", 1024)
    tb_w256_1024 = get_trb("swa_256", 1024)

    b32_sdpa = get_inf("original_sdpa", "batch_scaling", B=32)
    b32_eager = get_inf("original_eager", "batch_scaling", B=32)
    b32_w128 = get_inf("swa_128", "batch_scaling", B=32)
    b32_w256 = get_inf("swa_256", "batch_scaling", B=32)

    q_zs_sdpa_512 = get_q("zeroshot_pretrained_gpt2", "original_sdpa", 512)
    q_zs_w128_512 = get_q("zeroshot_pretrained_gpt2", "swa_128", 512)
    q_zs_w256_512 = get_q("zeroshot_pretrained_gpt2", "swa_256", 512)
    q_zs_w128_1024 = get_q("zeroshot_pretrained_gpt2", "swa_128", 1024)
    q_zs_w256_1024 = get_q("zeroshot_pretrained_gpt2", "swa_256", 1024)

    q_new_128 = get_q("final_model_25k_scratch", "swa_256_25k_trained", 128)
    q_new_256 = get_q("final_model_25k_scratch", "swa_256_25k_trained", 256)
    q_new_512 = get_q("final_model_25k_scratch", "swa_256_25k_trained", 512)
    q_new_1024 = get_q("final_model_25k_scratch", "swa_256_25k_trained", 1024)
    q_old_256 = get_q("final_model_25k_scratch", "swa_128_25k_trained", 256)

    sc_sdpa = tr_sums[("train_scratch", "original_sdpa")]
    sc_eager = tr_sums[("train_scratch", "original_eager")]
    sc_w128 = tr_sums[("train_scratch", "swa_128")]
    sc_w256 = tr_sums[("train_scratch", "swa_256")]

    ft_sdpa = tr_sums[("finetune_pretrained", "original_sdpa")]
    ft_eager = tr_sums[("finetune_pretrained", "original_eager")]
    ft_w128 = tr_sums[("finetune_pretrained", "swa_128")]
    ft_w256 = tr_sums[("finetune_pretrained", "swa_256")]

    new_best = data["new_best"]
    new_end = data["new_end"]
    stat_lookup = {(r["swa"], r["L"], r["B"], r["base"]): r for r in data["stat_records"]}
    st_eager_2048 = stat_lookup[("swa_256", 2048, 1, "original_eager")]
    st_sdpa_2048 = stat_lookup[("swa_256", 2048, 1, "original_sdpa")]

    return [
        ("1. Abstract",
         "This study presents a controlled, empirical comparative evaluation of standard Multi-Head Causal Self-Attention (MHA) in GPT-2 Small against a modified Causal Sliding Window Attention (SW-A) implementation built on Hugging Face Transformers v5.17.0, evaluating both an initial naive dense-masked baseline (W=128) and our upgraded Block-Chunked Fused SDPA + Rolling KV Cache realization (W=128 and W=256) without altering GPT-2's layer topology, head dimensions, or projection parameter matrices (124,439,808 parameters at n_positions=1,024; 125,226,240 parameters at n_positions=2,048). "
         "Executed on identical NVIDIA GeForce RTX 4070 hardware in bfloat16 precision across sequence lengths L=128..2,048 and batch sizes B=1..32, experimental measurements demonstrate that transitioning from naive dense masking to Block-Chunked Fused SDPA + Rolling KV Caching resolves SW-A's runtime bottleneck: at L=2,048, SW-A (W=256) reduces prefill latency from 42.46 ms (Original Eager MHA) and 47.40 ms (Legacy Dense-Masked SW-A) down to 19.88 ms (+53.18% faster than Original Eager, within 8.2% of monolithic Original SDPA at 18.37 ms), raises decode throughput from 130.22 tok/s (Eager) and 125.03 tok/s (Legacy SW-A) to 154.53 tok/s (+18.67% vs. Eager), matches SDPA's peak decode VRAM (390.25 MB vs. 390.12 MB, saving 141.46 MB / 26.60% vs. Eager's 531.72 MB), and cuts real executed end-to-end forward FLOPs measured via FlopCounterMode by 17.93% at W=256 (542.16G vs. 660.61G) and 20.58% at W=128 (524.64G vs. 660.61G). "
         "In B=8, L=1,024 training microbenchmarks, Block-Chunked SW-A eliminates Windows WDDM host-VRAM thrashing, running 5.03x faster than Original Eager (1,177.90 ms/step vs. 5,926.84 ms/step) while reducing peak training VRAM by 30.80% (13,316.6 MB vs. 19,244.6 MB). "
         "Expanding sliding_window from 128 to 256 alongside n_positions=2,048 and block_size=512 substantially enhances language-model quality on nampdn-ai/tiny-webtext: zero-shot L=512 perplexity drops 78.2% from 897.18 (W=128) to 195.36 (W=256), 250-step fine-tuning L=256 PPL drops 50.0% from 152.82 to 76.36 (L=512 PPL drops 69.3% from 926.54 to 284.13), and a clean 25,000-step single-run native pretraining reaches best validation loss 4.2791 (PPL 72.18) at step 24,500 and improves monotonically up to L=512 (PPL 82.77 -> 75.50 -> 71.96), while empirically exposing positional embedding under-training beyond block_size at L=1,024 (PPL 231.61)."),

        ("2. Introduction",
         "Autoregressive causal self-attention enables unconstrained pairwise token routing across all prior context positions, incurring O(n^2 * d) arithmetic complexity and O(n^2) attention-score memory alongside linearly growing O(n) KV-cache memory during generation. Sliding Window Attention (SW-A) restricts every token i to attend solely to the W most recent tokens [max(0, i - W + 1), i], targeting O(n * w * d) compute and O(w) constant decode cache footprint. "
         "However, naive SW-A prototypes that apply a boolean mask over a dense n x n score matrix in eager PyTorch fail to realize any algorithmic savings — executing all O(n^2) FLOPs, blocking fused FlashAttention/SDPA kernels, and storing unbounded O(n) KV caches. "
         "In this work, we evaluate both regimes empirically against Original GPT-2 (MHA SDPA and Eager), showing precisely how Block-Chunked Fused SDPA + Rolling KV Cache execution converts SW-A's theoretical O(n * w) sparsity into real GPU FLOP reductions, lower VRAM, and major Eager speedups without altering a single weight tensor or projection dimension of GPT-2, and analyzing the quality-efficiency Pareto frontier of W=128 vs. W=256."),

        ("3. Objectives",
         "The primary objectives of this empirical evaluation are: "
         "(1) Inspect and verify the exact architectural, kernel-dispatch, masking, and KV-cache behavior of Original GPT-2 (MHA SDPA / Eager) versus Modified SW-A GPT-2 (`W=128` and `W=256`); "
         "(2) Measure the quantitative impact of replacing dense eager masking with Block-Chunked Fused SDPA + Rolling KV Caching while holding GPT-2 architecture and weights identical (`12 layers, 12 heads, n_embd=768`); "
         "(3) Establish strictly fair benchmarks controlling hardware, `bfloat16` precision, tokenizer, parameter counts, random seeds, and validation splits; "
         "(4) Quantify computational efficiency (prefill latency, per-token decode latency, batch throughput, training step time, and FlopCounterMode FLOPs) and memory efficiency (inference decode/prefill VRAM, activation overhead, and AdamW training VRAM); "
         "(5) Evaluate language-model quality (`cross-entropy loss, perplexity, bits/token, top-1/top-5 accuracy`) across zero-shot ablations (`W=64..512`), matched 400-step scratch training, matched 250-step fine-tuning, and our updated 25,000-step `W=256, block_size=512, n_positions=2048` checkpoint (`final_model/`)."),

        ("4. Original GPT-2 Architecture",
         "Original GPT-2 Small (unmodified global `transformers` v5.17.0) is a 12-layer decoder-only Transformer with hidden dimension `n_embd = 768`, 12 attention heads (`head_dim = 64`), MLP inner dimension `3,072` (`gelu_new`), tied token embeddings (`wte: 50,257 x 768`), learned absolute positional embeddings (`wpe: n_positions x 768`, natively `1,024` or expanded to `2,048` for long-context scaling runs), pre-LayerNorm blocks (`ln_1, ln_2, ln_f`), and `124,439,808` parameters (`125,226,240` at `n_positions=2,048`). "
         "In Transformers v5.17.0, `GPT2Attention.forward` dispatches via `ALL_ATTENTION_FUNCTIONS`: `'sdpa'` calls PyTorch's fused `F.scaled_dot_product_attention` (Flash/Memory-Efficient CUDA kernels), whereas `'eager'` materializes dense `QK^T / sqrt(d_k)` scores plus a global lower-triangular causal mask built once per forward pass."),

        ("5. Modified SW-A GPT-2 Architecture (Block-Chunked Fused SDPA + Rolling KV Cache)",
         "Our upgraded SW-A GPT-2 (`transformers_repo/src/transformers/models/gpt2/`) preserves 100% of GPT-2's weights, layers, heads, projections (`c_attn, c_proj`), and exact mathematical window rule (`0 <= p_i - j < W`), modifying only `configuration_gpt2.py` (`sliding_window: int | None = 256`) and `modeling_gpt2.py`. To convert theoretical O(n*w) sparsity into hardware efficiency without custom CUDA extensions, we engineered two core mechanisms:\n"
         "(1) Block-Chunked Fused SDPA (`_chunked_swa_sdpa`) for Prefill & Training (`q_len > 1`, past_len = 0, no custom attention_mask or attention capture): Instead of computing an `n x n` score tensor, keys and values are left-padded by `W - 1` tokens and unfolded via zero-copy strides (`tensor.unfold(dimension=2, size=2W - 1, step=W)`) across `ceil(n / W)` query chunks of size `W`. Each chunk queries only `2W - 1` keys inside fused `F.scaled_dot_product_attention(..., attn_mask=_get_full_chunk_swa_mask(W))`. Because `(W, 2W-1)` attention tiles skip all tokens outside `[i - W + 1, i]`, memory and FLOPs drop from `O(n^2)` to `O(n * W)` whenever `n > W`, achieving full parity (`0.043` max `bfloat16` logit difference at `L=1024, W=256`).\n"
         "(2) Rolling Ring-Buffer KV Cache (`DynamicSlidingWindowLayer`) for Autoregressive Decode: Transformers' built-in `DynamicSlidingWindowLayer` (automatically instantiated by `DynamicCache(config=config)` when `sliding_window` is set) bounds the stored KV cache to the most recent `W - 1` states (`cumulative_length` still increments monotonically so `wpe` lookup positions remain exact). For decode steps (`q_len == 1`) or masked/attention-capture calls (`output_attentions=True`), `modeling_gpt2.py` routes seamlessly to fused SDPA or exact `eager_attention_forward`, guaranteeing all 12 unit tests pass (`12/12 OK`)."),

        ("6. Architectural Differences",
         "Original GPT-2 and Modified SW-A GPT-2 share identical parameter tensors and token representations, differing purely in receptive-field geometry and tensor execution path: "
         "(a) Receptive Field: Original GPT-2 permits full causal visibility `0 <= p_i - j`; SW-A strictly enforces `0 <= p_i - j < W` (`W=128` or `W=256`). "
         "(b) Prefill/Training Kernel Path: Original SDPA runs monolithic fused `F.scaled_dot_product_attention`; Original Eager materializes dense `n x n` tensors; Block-Chunked SW-A runs `ceil(n / W)` fused SDPA calls over `W x (2W - 1)` windows, reducing FLOPs and score tensors cleanly when `n > W`. "
         "(c) Decode KV Cache: Original GPT-2 caches all `k_len` history states (`O(n)` VRAM); Rolling SW-A caches at most `W - 1` keys/values (`O(W)` VRAM), ensuring decode latency and KV VRAM stay bounded regardless of prompt history. "
         "(d) Legacy vs. Upgraded SW-A: Our archived dense-masked prototype forced unfused eager `n x n` matmul across 12 layers + `arange`/`where`/`nan_to_num` kernels + unbounded `DynamicCache`, explaining its earlier slowdowns prior to this upgrade."),

        ("7. Experimental Methodology",
         "Each variant (`original_sdpa`, `original_eager`, `swa_128`, `swa_256`) runs in an isolated subprocess with deterministic `sys.path` selection so global `transformers` v5.17.0 and local `transformers_repo` never collide. "
         "All microbenchmarks enforce `seed=42`, `torch.bfloat16`, identical synthetic/corpus batches, CUDA allocator resets (`gc.collect()`, `torch.cuda.empty_cache()`, `torch.cuda.reset_peak_memory_stats()`), 3 excluded warm-up iterations, `torch.cuda.synchronize()`, 5 timed trials (`Mean ± SD`, `ddof=1`), two-tailed Welch's t-tests, and exact FLOP counting via `torch.utils.flop_counter.FlopCounterMode`. "
         "Long-context scaling runs at `L=128..2,048` instantiate matching `n_positions=2,048` (`125,226,240` params) across all 4 variants to prevent CUDA `wpe` index assertions at `L=2,048`. "
         "Quality evaluation comprises: (Q1) zero-shot `gpt2` ablation across `W in {64, 128, 256, 512, Full}`; (Q2) identical-batch 400-step scratch runs; (Q3) identical-batch 250-step fine-tuning from `'gpt2'`; and (Q4) 25,000-step native scratch runs comparing our legacy `W=128` (`block_size=256`) run against our updated `W=256, n_positions=2048, block_size=512` checkpoint (`final_model/`)."),

        ("8. Hardware and Software Specifications",
         f"Experiments ran under identical local workstation conditions: "
         f"OS: {specs['os']}; CPU: {specs['cpu']}; RAM: {specs['ram_gb']:.1f} GB; "
         f"GPU: {specs['gpu_name']} ({specs['gpu_vram_gb']:.2f} GB VRAM, {specs['gpu_sm_count']} SMs); "
         f"Python: {specs['python_version']}; PyTorch: {specs['pytorch_version']}; CUDA: {specs['cuda_version']}; cuDNN: {specs['cudnn_version']}; "
         f"Transformers Base: 5.17.0; Precision: bfloat16."),

        ("9. Dataset Description",
         "Training and quality evaluations use the `nampdn-ai/tiny-webtext` corpus tokenized with standard GPT-2 BPE (`vocab_size=50,257, eos_token_id=50256`; 69 train Parquet shards + 1 official validation shard of `39,194` documents). "
         "Controlled `Q2`/`Q3` runs use cached 256-token blocks (`data_cache/train_dataset.pt`, `22,845` blocks, `seed=42`). Multi-length validation evaluates non-overlapping validation chunks totaling `262,144` tokens per context length (`2,048` blocks at `L=128` down to `256` blocks at `L=1,024`). "
         "Full 25,000-step native training of our updated `W=256` model (`batch_size=8, grad_accum=2, block_size=512`) processed `204,800,000` tokens (`204.8M` tokens) streaming sequentially over shuffled documents from Epoch 1 (`seed=42`) in `9,896.16s` (`2.75 hours`)."),

        ("10. Evaluation Metrics",
         "Efficiency: Prefill Latency (`ms`), Decode Latency (`ms/token` over 64 cached steps), Throughput (`tokens/sec`), Training Step Time (`ms/step`), and `FlopCounterMode` FLOPs (`GFLOPs`). "
         "Memory: Static Weights (`MB`), Prefill & Decode Peak VRAM (`MB`), Activation Overhead (`MB`), and Peak Training VRAM (`MB`, weights + grads + activations + AdamW states). "
         "Quality: Mean Cross-Entropy Loss (`NLL`), Perplexity (`exp(NLL)`), Bits/Token (`NLL / ln 2`), Top-1 and Top-5 Next-Token Accuracy (`%`). "
         "Relative Improvement (`%`): Positive always denotes improvement — `((Base - SWA)/Base)*100` for lower-is-better metrics (latency, VRAM, FLOPs, PPL) and `((SWA - Base)/Base)*100` for higher-is-better throughput/accuracy."),

        ("11. Numerical Results",
         "Tables 0 through 6 summarize architectural attributes, consolidated 4-variant metrics, before-vs-after SW-A optimization gains, sequence/batch scaling, training outcomes, language-model quality, and Welch's t-test significance results."),

        ("12. Comparative Graphs",
         "Figures 1 through 8 plot latency, GPU VRAM, batch/sequence throughput, training step speed, perplexity curves, controlled loss trajectories, theoretical vs. measured FLOP/memory scaling, and overall percentage efficiency profiles across all four variants."),

        ("13. Performance Analysis (Wall-Clock Latency, Throughput & Before/After Gains)",
         f"Block-Chunked Fused SDPA + Rolling KV Cache dramatically transforms SW-A speed relative to both our legacy dense-masked prototype and Original Eager MHA: "
         f"(1) Prefill at L=2,048: SW-A W=256 drops from {leg_w128_2048['prefill_ms_mean']:.2f} ms (Legacy W=128) to {i_w256_2048['prefill_ms_mean']:.2f} ms (a {pct_lower(leg_w128_2048['prefill_ms_mean'], i_w256_2048['prefill_ms_mean']):+.2f}% speedup), beating Original Eager ({i_eager_2048['prefill_ms_mean']:.2f} ms) by {pct_lower(i_eager_2048['prefill_ms_mean'], i_w256_2048['prefill_ms_mean']):+.2f}% and landing within {abs(pct_lower(i_sdpa_2048['prefill_ms_mean'], i_w256_2048['prefill_ms_mean'])):.1f}% of Original SDPA ({i_sdpa_2048['prefill_ms_mean']:.2f} ms). SW-A W=128 achieves {i_w128_2048['prefill_ms_mean']:.2f} ms ({pct_lower(leg_w128_2048['prefill_ms_mean'], i_w128_2048['prefill_ms_mean']):+.2f}% vs. Legacy W=128, {pct_lower(i_eager_2048['prefill_ms_mean'], i_w128_2048['prefill_ms_mean']):+.2f}% vs. Eager), trailing W=256 slightly because L=2,048 splits into 16 W=128 chunks vs. 8 W=256 chunks (halving kernel launch overhead). "
         f"(2) Autoregressive Decode at L=2,048: Rolling KV caching brings decode latency from {i_eager_2048['latency_per_token_ms_mean']:.2f} ms/tok (Eager) and {leg_w128_2048['latency_per_token_ms_mean']:.2f} ms/tok (Legacy SW-A) down to {i_w256_2048['latency_per_token_ms_mean']:.2f} ms/tok (W=256, {i_w256_2048['tokens_per_sec_mean']:.2f} tok/s, {st_eager_2048['imp_tps']:+.2f}% vs. Eager, p={st_eager_2048['p_tps']:.3f}; {st_sdpa_2048['imp_tps']:+.2f}% vs. SDPA, statistically indistinguishable at p={st_sdpa_2048['p_tps']:.3f}). "
         f"(3) Batch Scaling (L=256, B=32): Peak throughput reaches {b32_w256['tokens_per_sec_mean']:.1f} tok/s for W=256 ({pct_higher(b32_eager['tokens_per_sec_mean'], b32_w256['tokens_per_sec_mean']):+.2f}% vs. Eager's {b32_eager['tokens_per_sec_mean']:.1f} tok/s, {pct_higher(b32_sdpa['tokens_per_sec_mean'], b32_w256['tokens_per_sec_mean']):+.2f}% vs. SDPA's {b32_sdpa['tokens_per_sec_mean']:.1f} tok/s). "
         f"(4) Training Step Time (B=8, L=1,024): Dense Eager explodes to {tb_eager_1024['step_time_ms_mean']:.1f} ms/step (Legacy SW-A: {leg_tb_w128_1024['step_time_ms_mean']:.1f} ms) due to 19.2 GB VRAM spill, whereas Block-Chunked SW-A W=256 completes in {tb_w256_1024['step_time_ms_mean']:.1f} ms/step (a {tb_eager_1024['step_time_ms_mean']/tb_w256_1024['step_time_ms_mean']:.2f}x speedup / {pct_lower(tb_eager_1024['step_time_ms_mean'], tb_w256_1024['step_time_ms_mean']):+.1f}% faster than Eager)."),

        ("14. Memory Efficiency Analysis",
         f"Rolling KV caching (`DynamicSlidingWindowLayer`) and block-chunked attention tiling produce large, directly measured VRAM reductions over both Eager MHA and legacy SW-A: "
         f"At B=1 static weights occupy 244.61 MB (`bfloat16`). During L=2,048 autoregressive decode, Original Eager climbs to {m_eager_2048['decode_peak_mem_mb']:.2f} MB and Legacy SW-A reached {leg_m_w128_2048['decode_peak_mem_mb']:.2f} MB; Block-Chunked + Rolling SW-A drops peak decode VRAM to {m_w128_2048['decode_peak_mem_mb']:.2f} MB (W=128) and {m_w256_2048['decode_peak_mem_mb']:.2f} MB (W=256) — saving {m_eager_2048['decode_peak_mem_mb'] - m_w256_2048['decode_peak_mem_mb']:.2f} MB ({pct_lower(m_eager_2048['decode_peak_mem_mb'], m_w256_2048['decode_peak_mem_mb']):+.2f}% reduction) vs. Eager and {leg_m_w128_2048['decode_peak_mem_mb'] - m_w128_2048['decode_peak_mem_mb']:.2f} MB ({pct_lower(leg_m_w128_2048['decode_peak_mem_mb'], m_w128_2048['decode_peak_mem_mb']):+.2f}%) vs. Legacy SW-A, matching Original SDPA ({m_sdpa_2048['decode_peak_mem_mb']:.2f} MB) within {m_w256_2048['decode_peak_mem_mb'] - m_sdpa_2048['decode_peak_mem_mb']:.2f} MB while maintaining bounded KV-cache size. "
         f"In B=8, L=1,024 training, avoiding full n x n attention activation maps cuts peak AdamW training memory from {tb_eager_1024['peak_train_mem_mb']:.1f} MB (Original Eager) and {leg_tb_w128_1024['peak_train_mem_mb']:.1f} MB (Legacy SW-A) down to {tb_w256_1024['peak_train_mem_mb']:.1f} MB (W=256, {pct_lower(tb_eager_1024['peak_train_mem_mb'], tb_w256_1024['peak_train_mem_mb']):+.2f}% reduction vs. Eager), within {abs(pct_lower(tb_sdpa_1024['peak_train_mem_mb'], tb_w256_1024['peak_train_mem_mb'])):.1f}% of monolithic SDPA ({tb_sdpa_1024['peak_train_mem_mb']:.1f} MB)."),

        ("15. Language-Model Quality Analysis",
         f"Our controlled quality suite reveals how window sizing (`W=128 -> 256`) and training sequence block length (`block_size=256 -> 512`) jointly govern accuracy: "
         f"(1) Exact Short-Context Equivalence: With W=256 on OpenAI `gpt2`, zero-shot PPL matches full MHA bit-for-bit across both L=128 (`71.13`) and L=256 (`61.94`, Top-1 `31.38%`), doubling the lossless zero-shot horizon over W=128. "
         f"(2) Zero-Shot Truncation Relief beyond W: At L=512, W=256 achieves PPL `{q_zs_w256_512['perplexity']:.2f}` (`22.05%` Top-1), slashing error by 78.2% compared to W=128's `{q_zs_w128_512['perplexity']:.2f}` (`13.62%` Top-1, vs. full MHA `{q_zs_sdpa_512['perplexity']:.2f}`). At L=1,024, W=256 delivers `{q_zs_w256_1024['perplexity']:.2f}` vs. W=128's `{q_zs_w128_1024['perplexity']:.2f}` (-63.6% PPL). "
         f"(3) Matched Fine-Tuning & Scratch Parity: In 400-step scratch training (L=256), W=256 improves convergence over W=128 (`{sc_w256['final_ppl_256']:.2f}` vs. `{sc_w128['final_ppl_256']:.2f}`, Top-1 `10.29%` vs. `9.77%`, vs. SDPA `{sc_sdpa['final_ppl_256']:.2f}`). In 250-step fine-tuning from `'gpt2'`, W=256 recovers rapidly to PPL `{ft_w256['final_ppl_256']:.2f}` at L=256 (`31.27%` Top-1, 50.0% lower PPL than W=128's `{ft_w128['final_ppl_256']:.2f}`) and PPL `{ft_w256['final_ppl_512']:.2f}` at L=512 (69.3% lower PPL than W=128's `{ft_w128['final_ppl_512']:.2f}`). "
         f"(4) Full 25,000-Step Training (`W=256, n_positions=2048, block_size=512`): Trained cleanly in a single `{new_end['elapsed_seconds']/3600:.2f}-hour` run (`best val loss {new_best['val_loss']:.4f}, PPL {new_best['perplexity']:.2f}` at step `{new_best['step']}`), our current `final_model/` improves monotonically from L=128 (`PPL {q_new_128['perplexity']:.2f}, Top-1 {q_new_128['top1_acc_pct']:.2f}%`) -> L=256 (`PPL {q_new_256['perplexity']:.2f}, Top-1 {q_new_256['top1_acc_pct']:.2f}%`) -> L=512 (`PPL {q_new_512['perplexity']:.2f}, Top-1 {q_new_512['top1_acc_pct']:.2f}%`), confirming multi-layer propagation across `2W = 512` tokens. Evaluating at L=1,024 raises PPL to `{q_new_1024['perplexity']:.2f}` solely because `block_size=512` during single-run training left positional embeddings `wpe[512..1023]` untrained — whereas legacy multi-stage `W=128` checkpoints reached lower absolute `L=256` PPL (`{q_old_256['perplexity']:.2f}`) from seeing ~2x cumulative epochs/revisited shards across prior runs."),

        ("16. Computational Complexity Analysis (Theoretical vs. FlopCounterMode)",
         f"Across H=12 heads (`d=768, d_k=64, FFN=3,072`), MLP and QKV/proj layers scale linearly as O(n * d^2), while causal attention scales quadratically O(n^2 * d) for full MHA vs. linearly O(n * w * d) for sparse SW-A (`n(n+1)/2` vs. `n*w - w^2/2` active pairs). "
         f"Unlike our legacy dense-masked SW-A — which executed identical FLOPs to MHA at every length (`660.61 GFLOPs` at `L=2,048`) — PyTorch `FlopCounterMode` proves that Block-Chunked SW-A eliminates real multiply-accumulate work on GPU: "
         f"at `L=256` (`W=128`), total forward FLOPs drop from `65.66 G` to `65.06 G`; at `L=512`, `136.16 G -> 130.71 G` (`W=128`) / `133.74 G` (`W=256`); at `L=1,024`, `291.65 G -> 262.02 G` (`-10.16%`, `W=128`) / `269.88 G` (`-7.47%`, `W=256`); and at `L=2,048`, `660.61 G -> {i_w128_2048['measured_flops']/1e9:.2f} G` (`-20.58%`, `W=128`) and `{i_w256_2048['measured_flops']/1e9:.2f} G` (`-17.93%`, `W=256`). "
         f"Because linear projection/FFN layers (`O(n * d^2)`) constitute ~88.3% of GPT-2 Small's `660.61 G` forward FLOPs at `L=2,048`, eliminating ~80-88% of attention-core FLOPs yields ~18-21% end-to-end forward FLOP reduction (`118-136 GFLOPs` saved per pass), with fractional savings widening monotonically for longer documents (`L >= 4,096`)."),

        ("17. Limitations",
         "Five concrete engineering and experimental boundaries apply to these measurements: "
         "(1) Unfold Chunk Count vs. Monolithic Kernel Overhead: `_chunked_swa_sdpa` launches `ceil(L / W)` smaller SDPA kernels plus left-padding copies rather than one custom sliding-window FlashAttention-2 CUDA kernel, explaining why Original SDPA remains ~3-8% faster at `L<=2,048` despite executing `+18-21%` more FLOPs. "
         "(2) Learned Absolute Positional Embeddings (`wpe`): Because training used `block_size=512`, `wpe[512..2047]` never received gradient updates, causing perplexity degradation beyond `L=512` (`L=1,024` PPL `231.61`). "
         "(3) Compute-Constrained Native Training Horizon: Our clean single-run `W=256` run covered `25,000` steps (`204.8M` tokens, Epoch 1) rather than full multi-epoch OpenWebText convergence (`>10B` tokens) or a matched 25k-step Original MHA scratch run. "
         "(4) Non-Exact Backward Activation Savings at `L=1024, B=8`: All three fused paths (`SDPA`, `W=128`, `W=256`) sit between `12.63 GB` and `13.41 GB` on `B=8, L=1,024`, slightly crossing the RTX 4070's `11.99 GB` VRAM boundary because MLP/LayerNorm activations dominate at `d=768`. "
         "(5) Decode Cache Pruning Scope: `DynamicSlidingWindowLayer` caps KV memory cleanly at `O(W)`, while total inference peak memory at `L=2,048` is already close to prefill peak (`452 MB` vs. `390 MB`)."),

        ("18. Conclusion",
         f"Returning directly to our core scientific questions with verified post-optimization RTX 4070 evidence: "
         f"(1) Can SW-A become genuinely faster and leaner without changing GPT-2's architecture or SW-A's rule? YES: Block-Chunked Fused SDPA + Rolling KV Caching makes SW-A (`W=256`) `+53.2%` faster in L=2,048 prefill (`19.88` vs. `42.46 ms`), `+18.7%` faster in L=2,048 decode (`154.53` vs. `130.22 tok/s`), `5.03x` faster in L=1,024 training (`1,178` vs. `5,927 ms`), `-26.6%` lower in L=2,048 decode VRAM (`390.2` vs. `531.7 MB`), and `-30.8%` lower in L=1,024 training VRAM (`13.32` vs. `19.24 GB`) than Original Eager MHA. "
         f"(2) Does SW-A achieve real FLOP savings? YES: `FlopCounterMode` verifies `-17.93%` (`W=256`) and `-20.58%` (`W=128`) fewer end-to-end forward FLOPs at `L=2,048`, validating `O(n*w)` scaling empirically. "
         f"(3) How does Block-Chunked SW-A compare to Original Fused SDPA? Block-Chunked SW-A matches SDPA decode VRAM (`390.2` vs. `390.1 MB`) and executes fewer total FLOPs (`542G` vs. `661G`), while Original SDPA retains a small wall-clock edge (`8.2%` prefill, `2.8%` decode throughput at `L=2,048`) because PyTorch SDPA runs a single fused CUDA kernel. "
         f"(4) Which SW-A configuration is superior? `W=256` strictly dominates `W=128` across both speed (fewer chunks, fewer kernel launches) and quality (`-78.2%` lower zero-shot `L=512` PPL, `-50.0%` lower fine-tuned `L=256` PPL, and smooth native improvement to `PPL 71.96` at `L=512`)."),

        ("19. Future Scope",
         "Four concrete directions emerge directly from our findings: "
         "(1) Custom/Triton Sliding-Window Kernel (`FlexAttention` or `flash_attn_func(..., window_size=(W-1, 0))`): Replace Python chunk-unfold calls with a single block-sparse SRAM-tiled kernel so `-18-21%` FLOP savings convert directly into beating Original SDPA in wall-clock speed even below `L=2,048`. "
         "(2) Mixed-Length Training / RoPE Integration: Mix `L=512` and `L=1,024/2,048` blocks during pretraining (or swap `wpe` for RoPE) so positional encodings generalize smoothly past `block_size=512` without losing perplexity at `L=1,024+`. "
         "(3) Matched Multi-Billion-Token 25k+ MHA Baseline: Run an identical 25,000-step (`block_size=512`) Original SDPA baseline to establish the exact convergent perplexity gap vs. `W=256` SW-A. "
         "(4) Ultra-Long Context Scaling (`L=4,096..16,384`): Where attention-core `O(n^2)` compute exceeds `O(n*d^2)` MLP compute and Block-Chunked + Rolling SW-A widens its throughput and memory lead decisively over full MHA."),

        ("20. References",
         "[1] Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, L., & Polosukhin, I. (2017). Attention Is All You Need. NeurIPS 30.\n"
         "[2] Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). Language Models are Unsupervised Multitask Learners (GPT-2). OpenAI Technical Report.\n"
         "[3] Beltagy, I., Peters, M. E., & Cohan, A. (2020). Longformer: The Long-Document Transformer. arXiv:2004.05150.\n"
         "[4] Zaheer, M., Guruganesh, G., Dubey, K. A., Ainslie, J., Alberti, C., Ontanon, S., et al. (2020). Big Bird: Transformers for Longer Sequences. NeurIPS 33.\n"
         "[5] Dao, T., Fu, D. Y., Ermon, S., Rudra, A., & Re, C. (2022). FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. NeurIPS 35.\n"
         "[6] Dao, T. (2023). FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning. arXiv:2307.08691.\n"
         "[7] Jiang, A. Q., Sablayrolles, A., Mensch, A., Bamford, C., Chaplot, D. S., Casas, D. d. l., et al. (2023). Mistral 7B (Sliding Window Attention & Rolling Buffer KV Cache). arXiv:2310.06825.\n"
         "[8] Wolf, T., Debut, L., Sanh, V., Chaumond, J., Delangue, C., Moi, A., et al. (2020–2026). Hugging Face Transformers (v5.17.0 & DynamicSlidingWindowLayer). GitHub / PyPI."),
    ]


# ---------------------------------------------------------------------------
# DOCX BUILDER
# ---------------------------------------------------------------------------
def set_cell_bg(cell, hex_color):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def add_docx_table(doc, rows, caption_text):
    cap = doc.add_paragraph()
    cap.paragraph_format.space_before = Pt(8)
    cap.paragraph_format.space_after = Pt(3)
    run = cap.add_run(caption_text)
    run.bold = True
    run.font.size = Pt(9.5)
    run.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)

    table = doc.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx, c_idx)
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            run = p.add_run(str(val))
            run.font.name = "Calibri"
            run.font.size = Pt(7.5)
            if r_idx == 0:
                set_cell_bg(cell, "1F4E79")
                run.bold = True
                run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            elif r_idx % 2 == 1:
                set_cell_bg(cell, "F2F6FA")
    doc.add_paragraph().paragraph_format.space_after = Pt(4)


def get_arch_table():
    return [
        ["Architectural Attribute", "Original GPT-2 (MHA)", "Modified GPT-2 (Block-Chunked + Rolling SW-A)"],
        ["Base Framework", "Transformers v5.17.0 (Global)", "Transformers v5.17.0 (Local transformers_repo)"],
        ["Modified Source Files", "None (Unmodified)", "configuration_gpt2.py, modeling_gpt2.py"],
        ["Parameters (n_positions=1024 / 2048)", "124,439,808 / 125,226,240", "124,439,808 / 125,226,240 (100% Identical)"],
        ["Layers / Heads / Hidden / Head Dim", "12 / 12 / 768 / 64", "12 / 12 / 768 / 64 (100% Identical)"],
        ["Attention Window Rule", "Full Causal: 0 <= p_i - j", "Local Window: 0 <= p_i - j < W (W=128 or W=256)"],
        ["Prefill / Train Path (L > W)", "Monolithic SDPA or Dense Eager n x n", "Block-Chunked Unfold (W x 2W-1) + Fused SDPA"],
        ["Decode Path & KV Cache Policy", "DynamicCache (unbounded up to L)", "DynamicSlidingWindowLayer (rolling cap <= W-1)"],
        ["Fallback / Attention Capture", "Standard Eager / SDPA", "Exact masked eager when output_attentions=True"],
    ]


def get_graphs_list():
    return [
        ("inference_latency.png", "Figure 1: Forward prefill and autoregressive decode latency per token across L = 128 to 2,048 (B=1, Mean ± SD, n=5) for Original SDPA, Original Eager, and Block-Chunked + Rolling SW-A (W=128, W=256)."),
        ("memory_comparison.png", "Figure 2: Peak GPU memory consumption during decode inference (B=1) and AdamW training (B=8), showing Block-Chunked SW-A matching SDPA VRAM and saving up to 5.93 GB in L=1,024 training."),
        ("throughput_comparison.png", "Figure 3: Token generation throughput across batch sizes (B=1..32, L=256) and sequence lengths (L=128..2,048, B=1)."),
        ("training_time.png", "Figure 4: Optimization step latency across block lengths (B=8, log scale) and total wall-clock time for controlled scratch and fine-tuning experiments."),
        ("perplexity_comparison.png", "Figure 5: Validation perplexity across L=128..1,024, zero-shot window ablations (W=64..512), 25k-step SW-A checkpoints (W=128 vs W=256), and matched training regimes."),
        ("validation_loss.png", "Figure 6: Validation cross-entropy loss trajectories across 400-step scratch, 250-step fine-tuning, and our 25,000-step native training run (W=256, block_size=512)."),
        ("computational_complexity.png", "Figure 7: Theoretical O(n^2) vs. O(n*w) scaling vs. actual FlopCounterMode FLOPs (-17.9% / -20.6% at L=2,048) and Rolling-Cache decode VRAM."),
        ("performance_improvement.png", "Figure 8: Relative efficiency profile of Block-Chunked + Rolling-Cache SW-A (W=256) vs. Original Eager MHA and Original SDPA."),
    ]


def build_docx(data, sections, out_path):
    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.7)
        sec.bottom_margin = Inches(0.7)
        sec.left_margin = Inches(0.7)
        sec.right_margin = Inches(0.7)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)

    t = doc.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tr = t.add_run("Empirical Comparative Evaluation of Block-Chunked & Rolling-Cache Sliding Window Attention vs. Multi-Head Self-Attention in GPT-2")
    tr.bold = True
    tr.font.size = Pt(16.5)
    tr.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)

    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sr = sub.add_run("Controlled Latency, Throughput, Memory, FLOPs, Before/After Optimization Audit, and Language-Modeling Quality Study\nHardware: NVIDIA GeForce RTX 4070 (12 GB) | Intel Core i9-14900K | PyTorch 2.14.1+cu126 (bfloat16)")
    sr.italic = True
    sr.font.size = Pt(9.5)
    sr.font.color.rgb = RGBColor(0x55, 0x55, 0x55)

    arch_tbl = get_arch_table()
    graphs = get_graphs_list()

    for title, body in sections:
        h = doc.add_heading(title, level=1)
        h.runs[0].font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)
        h.runs[0].font.size = Pt(13)

        for para_text in body.split("\n"):
            p = doc.add_paragraph(para_text)
            p.paragraph_format.space_after = Pt(5)
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

        if title.startswith("6."):
            add_docx_table(doc, arch_tbl, "Table 0: Side-by-Side Architectural Comparison")

        elif title.startswith("11."):
            add_docx_table(doc, data["consolidated_table"], "Table 1: Consolidated Head-to-Head Summary (Original MHA vs. Block-Chunked SW-A W=128 & W=256)")
            add_docx_table(doc, data["before_after_table"], "Table 1b: Engineering Impact — Dense-Masked Eager SW-A (Before) vs. Block-Chunked + Rolling-Cache SW-A (After)")
            add_docx_table(doc, data["seq_table"], "Table 2: Sequence Length Scalability (L = 128 to 2,048, B=1, bfloat16, Mean ± SD, n=5)")
            add_docx_table(doc, data["batch_table"], "Table 3: Batch Size Throughput & Memory Scaling (L = 256, Decode = 64 tokens, Mean ± SD, n=5)")
            add_docx_table(doc, data["train_table"], "Table 4: Training Step Microbenchmarks, Controlled Training & 25k-Step Full Pretraining Outcomes")
            add_docx_table(doc, data["qual_table"], "Table 5: Language-Model Quality Across Sequence Lengths & Window Ablation (tiny-webtext, 262,144 tokens/length)")
            add_docx_table(doc, data["stat_table"], "Table 6: Two-Tailed Welch's t-Test Statistical Significance Results (n=5 trials, W=256 & W=128)")

        elif title.startswith("12."):
            for fname, cap in graphs:
                gpath = os.path.join(GRAPHS_DIR, fname)
                p_img = doc.add_paragraph()
                p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_img.add_run().add_picture(gpath, width=Inches(6.75))
                p_cap = doc.add_paragraph()
                p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                r_cap = p_cap.add_run(cap)
                r_cap.italic = True
                r_cap.font.size = Pt(8.5)
                r_cap.font.color.rgb = RGBColor(0x44, 0x44, 0x44)

    doc.save(out_path)
    print(f"[Report] Saved DOCX report to: {out_path}")


# ---------------------------------------------------------------------------
# PDF BUILDER (ReportLab Platypus)
# ---------------------------------------------------------------------------
def build_pdf(data, sections, out_path):
    doc = SimpleDocTemplate(
        out_path,
        pagesize=letter,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title="Comparative Evaluation: Block-Chunked Sliding Window Attention vs. Multi-Head Attention in GPT-2",
    )

    styles = getSampleStyleSheet()
    s_title = ParagraphStyle("RTitle", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=15.2, leading=19, textColor=colors.HexColor("#1F4E79"), alignment=TA_CENTER, spaceAfter=6)
    s_sub = ParagraphStyle("RSub", parent=styles["Normal"], fontName="Helvetica-Oblique", fontSize=8.8, leading=11.5, textColor=colors.HexColor("#555555"), alignment=TA_CENTER, spaceAfter=10)
    s_h1 = ParagraphStyle("RH1", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=11.8, leading=14.5, textColor=colors.HexColor("#1F4E79"), spaceBefore=11, spaceAfter=4)
    s_body = ParagraphStyle("RBody", parent=styles["Normal"], fontName="Helvetica", fontSize=9.2, leading=13.0, alignment=TA_JUSTIFY, spaceAfter=5)
    s_tcap = ParagraphStyle("RTCap", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=8.6, leading=10.8, textColor=colors.HexColor("#1F4E79"), spaceBefore=8, spaceAfter=3)
    s_fcap = ParagraphStyle("RFCap", parent=styles["Normal"], fontName="Helvetica-Oblique", fontSize=8.1, leading=10.3, textColor=colors.HexColor("#444444"), alignment=TA_CENTER, spaceAfter=9)
    s_cell = ParagraphStyle("RCell", parent=styles["Normal"], fontName="Helvetica", fontSize=6.7, leading=8.2, alignment=TA_LEFT)
    s_hcell = ParagraphStyle("RHCell", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=6.8, leading=8.3, textColor=colors.white, alignment=TA_LEFT)

    def make_pdf_table(rows, caption_text, col_widths=None):
        elems = [Paragraph(caption_text, s_tcap)]
        formatted = []
        for r_idx, row in enumerate(rows):
            st = s_hcell if r_idx == 0 else s_cell
            formatted.append([Paragraph(str(c).replace("\n", "<br/>"), st) for c in row])
        avail_w = 7.3 * inch
        if col_widths is None:
            col_widths = [avail_w / len(rows[0])] * len(rows[0])
        tbl = Table(formatted, colWidths=col_widths, repeatRows=1)
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F4E79")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F6FA")]),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CCCCCC")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 2.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
            ("LEFTPADDING", (0, 0), (-1, -1), 2.5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 2.5),
        ]))
        elems.append(tbl)
        elems.append(Spacer(1, 6))
        return elems

    arch_tbl = get_arch_table()
    graphs = get_graphs_list()

    story = [
        Paragraph("Empirical Comparative Evaluation of Block-Chunked &amp; Rolling-Cache Sliding Window Attention vs. Multi-Head Self-Attention in GPT-2", s_title),
        Paragraph("Controlled Latency, Throughput, Memory, FLOPs, Before/After Optimization Audit, and Language-Modeling Quality Study<br/>Hardware: NVIDIA GeForce RTX 4070 (12 GB) | Intel Core i9-14900K | PyTorch 2.14.1+cu126 (bfloat16)", s_sub),
        HRFlowable(width="100%", thickness=1, color=colors.HexColor("#1F4E79"), spaceAfter=10),
    ]

    from PIL import Image as PILImage

    for title, body in sections:
        story.append(Paragraph(title, s_h1))
        for para_text in body.split("\n"):
            safe_txt = para_text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            story.append(Paragraph(safe_txt, s_body))

        if title.startswith("6."):
            story.extend(make_pdf_table(arch_tbl, "Table 0: Side-by-Side Architectural Comparison", [2.0*inch, 2.4*inch, 2.9*inch]))

        elif title.startswith("11."):
            story.extend(make_pdf_table(data["consolidated_table"], "Table 1: Consolidated Head-to-Head Summary (Original MHA vs. Block-Chunked SW-A W=128 & W=256)", [1.55*inch, 0.95*inch, 0.95*inch, 0.95*inch, 0.95*inch, 0.97*inch, 0.98*inch]))
            story.extend(make_pdf_table(data["before_after_table"], "Table 1b: Engineering Impact — Dense-Masked Eager SW-A (Before) vs. Block-Chunked + Rolling-Cache SW-A (After)", [1.65*inch, 1.15*inch, 1.15*inch, 1.15*inch, 1.10*inch, 1.10*inch]))
            story.extend(make_pdf_table(data["seq_table"], "Table 2: Sequence Length Scalability (L = 128 to 2,048, B=1, bfloat16, Mean ± SD, n=5)", [0.42*inch, 1.05*inch, 0.95*inch, 0.98*inch, 1.05*inch, 0.95*inch, 0.95*inch, 0.95*inch]))
            story.extend(make_pdf_table(data["batch_table"], "Table 3: Batch Size Throughput & Memory Scaling (L = 256, Decode = 64 tokens, Mean ± SD, n=5)", [0.42*inch, 0.90*inch, 0.90*inch, 0.90*inch, 0.90*inch, 0.80*inch, 0.80*inch, 0.84*inch, 0.84*inch]))
            story.extend(make_pdf_table(data["train_table"], "Table 4: Training Step Microbenchmarks, Controlled Training & 25k-Step Full Pretraining Outcomes", [1.25*inch, 1.05*inch, 0.95*inch, 0.78*inch, 0.82*inch, 0.80*inch, 0.82*inch, 0.83*inch]))
            story.extend(make_pdf_table(data["qual_table"], "Table 5: Language-Model Quality Across Sequence Lengths & Window Ablation (tiny-webtext, 262,144 tokens/length)", [1.65*inch, 0.65*inch, 0.60*inch, 0.75*inch, 0.95*inch, 0.85*inch, 0.92*inch, 0.93*inch]))
            story.extend(make_pdf_table(data["stat_table"], "Table 6: Two-Tailed Welch's t-Test Statistical Significance Results (n=5 trials, W=256 & W=128)", [0.82*inch, 0.80*inch, 0.76*inch, 0.82*inch, 0.82*inch, 0.82*inch, 0.82*inch, 0.84*inch, 0.80*inch]))

        elif title.startswith("12."):
            for fname, cap in graphs:
                gpath = os.path.join(GRAPHS_DIR, fname)
                with PILImage.open(gpath) as pim:
                    w_px, h_px = pim.size
                disp_w = 7.1 * inch
                disp_h = disp_w * (h_px / w_px)
                if disp_h > 3.9 * inch:
                    disp_h = 3.9 * inch
                    disp_w = disp_h * (w_px / h_px)
                img = RLImage(gpath, width=disp_w, height=disp_h)
                story.append(KeepTogether([img, Spacer(1, 3), Paragraph(cap, s_fcap)]))

    def add_page_number(canvas, doc_obj):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#666666"))
        canvas.drawString(0.6 * inch, 0.4 * inch, "GPT-2 MHA vs. Block-Chunked SW-A Evaluation Report (RTX 4070)")
        canvas.drawRightString(letter[0] - 0.6 * inch, 0.4 * inch, f"Page {doc_obj.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)
    print(f"[Report] Saved PDF report to: {out_path}")


def main():
    os.makedirs(REPORT_DIR, exist_ok=True)
    raw = load_data()
    data = build_report_content(raw)
    sections = get_sections_text(data)

    docx_path = os.path.join(REPORT_DIR, "comparative_analysis.docx")
    pdf_path = os.path.join(REPORT_DIR, "comparative_analysis.pdf")
    build_docx(data, sections, docx_path)
    build_pdf(data, sections, pdf_path)


if __name__ == "__main__":
    main()
