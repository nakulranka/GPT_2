# GPT-2 with Causal Sliding Window Attention (SWA)

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Model: GPT--2 Small](https://img.shields.io/badge/Model-GPT--2_Small_(124M)-green.svg)]()
[![Sliding Window](https://img.shields.io/badge/Attention-Sliding_Window_W=128-orange.svg)]()

A complete, production-ready PyTorch implementation of **GPT-2 Small (124M)** featuring **Causal Sliding Window Attention (SWA)**. 

The repository includes **pre-trained weights** out of the box (trained on 204.8M tokens across all 69 shards of `tiny-webtext` on an NVIDIA RTX 4070). When you clone this repository, you can **immediately run text generation locally without any additional training or downloading**.

---

## ⚡ Quick Start: Run Locally in 3 Steps

No training or external weight downloads required. Everything is self-contained.

### 1. Clone the Repository
```bash
git clone https://github.com/nakulranka/GPT_2.git
cd GPT_2
```

### 2. Set Up Virtual Environment & Dependencies
```bash
# Create and activate virtual environment
# On Windows:
python -m venv venv
venv\Scripts\activate

# On Linux / macOS:
python3 -m venv venv
source venv/bin/activate

# Install required dependencies
pip install -r requirements.txt
```

*(Optional: For GPU acceleration on Windows/Linux, install the CUDA-enabled PyTorch build matching your system from [pytorch.org](https://pytorch.org/get-started/locally/).)*

### 3. Run Inference Immediately!

#### Option A: Interactive CLI Mode
Chat with the model interactively:
```bash
python generate.py --interactive
```
Example session:
```text
Enter prompt > Artificial intelligence is
[Generation] Sliding Window Attention Active: W=128
Completion:
 the most exciting technology to emerge. But it’s also an incredibly difficult field for any company...

Enter prompt > Once upon a time
[Generation] Sliding Window Attention Active: W=128
Completion:
, there was an old farmer who lived in the village of Agios Konstantinos. He worked hard every day...
```

#### Option B: Single Prompt Generation
```bash
python generate.py --prompt "The future of space exploration is" --max_new_tokens 50
```

#### Option C: Question & Answer Prompting
Because base GPT-2 is a pre-trained autocomplete model (not instruction fine-tuned with RLHF), format question queries using standard `Q:` and `A:` conditioning:
```bash
python generate.py --prompt "Q: What is a computer?\nA: A computer is" --max_new_tokens 40
```

#### Option D: Experiment with Sliding Window Sizes on the Fly
You can dynamically override the attention window ($W$) during inference:
```bash
# Test with window size 64, 256, or 512 tokens
python generate.py --prompt "In a distant galaxy" --sliding_window 256 --max_new_tokens 50
```

---

## 🧠 Architectural Overview: Causal Sliding Window Attention

Standard GPT-2 uses **full multi-head causal attention**, where every query token attends to all preceding tokens up to the maximum context window ($O(N^2)$ compute and memory complexity).

In this repository, attention is restricted to a **local sliding window of size $W$**:

$$\text{Attention}(Q, K, V) = \text{Softmax}\left(\frac{Q K^T}{\sqrt{d_k}} + M\right) V$$

Where the causal sliding window mask $M_{i, j}$ for query position $p_i$ and key position $j$ is:

$$M_{i, j} = \begin{cases} 0, & \text{if } 0 \le p_i - j < W \\ -\infty, & \text{otherwise} \end{cases}$$

```
Standard Dense Causal Attention (O(N^2))    Causal Sliding Window Attention (W=4) (O(N * W))
         Key Positions                              Key Positions
       0  1  2  3  4  5  6  7                     0  1  2  3  4  5  6  7
Q  0 [ 1  0  0  0  0  0  0  0 ]             Q  0 [ 1  0  0  0  0  0  0  0 ]
u  1 [ 1  1  0  0  0  0  0  0 ]             u  1 [ 1  1  0  0  0  0  0  0 ]
e  2 [ 1  1  1  0  0  0  0  0 ]             e  2 [ 1  1  1  0  0  0  0  0 ]
r  3 [ 1  1  1  1  0  0  0  0 ]             r  3 [ 1  1  1  1  0  0  0  0 ]
y  4 [ 1  1  1  1  1  0  0  0 ]             y  4 [ 0  1  1  1  1  0  0  0 ]  <- tokens older than
   5 [ 1  1  1  1  1  1  0  0 ]                5 [ 0  0  1  1  1  1  0  0 ]     W=4 are masked out!
   6 [ 1  1  1  1  1  1  1  0 ]                6 [ 0  0  0  1  1  1  1  0 ]
   7 [ 1  1  1  1  1  1  1  1 ]                7 [ 0  0  0  0  1  1  1  1 ]
```

### Key Differences: Window Size ($W$) vs Max Context Window ($L_{\max}$)
- **Max Context Window ($L_{\max} = 1024$):** The maximum total document length the model can process, governed by the positional embedding matrix (`wpe`).
- **Sliding Window Size ($W = 128$):** The number of immediate preceding tokens each attention layer looks at. Even though the sequence can grow up to 1024 tokens, each layer focuses its computation on the most recent $W$ tokens.
- **Hierarchical Receptive Field:** Across 12 stacked transformer layers, information propagates across $12 \times W$ tokens through higher layers, combining linear computational efficiency with deep contextual aggregation.

---

## 📦 Pre-Trained Model & GitHub Sharding

GitHub imposes a strict 100 MB file limit. Standard GPT-2 float32 safetensors take ~497 MB. To ensure the model can be cloned and executed immediately without external storage or Git LFS setup:

- Weights are saved in `bfloat16` precision in `final_model/`.
- Weights are sharded into 4 chunks (all $< 81$ MB):
  - `model-00001-of-00004.safetensors` (80.3 MB)
  - `model-00002-of-00004.safetensors` (80.3 MB)
  - `model-00003-of-00004.safetensors` (11.0 MB)
  - `model-00004-of-00004.safetensors` (77.2 MB)
  - `model.safetensors.index.json` (11 KB)
  - `config.json`, `tokenizer.json`, `tokenizer_config.json`

Hugging Face's `AutoModelForCausalLM` and `generate.py` assemble these shards automatically on load.

---

## 🔬 Generation Options & Hyperparameters

`generate.py` provides several flags for customizable text generation:

| Parameter | Default | Description |
|---|---|---|
| `--prompt` | `"Artificial intelligence and sliding window attention"` | Starting input prompt |
| `--model_path` | `./final_model` | Path to model directory |
| `--interactive` | `False` | Launch interactive REPL prompt session |
| `--sliding_window` | `128` | Sliding window size $W$ (e.g. 64, 128, 256, 512) |
| `--max_new_tokens`| `40` | Maximum number of new tokens to generate |
| `--temperature` | `0.8` | Sampling temperature (lower = more deterministic, 0 = greedy) |
| `--top_k` | `40` | Top-K sampling pool filter |
| `--repetition_penalty` | `1.3` | Penalizes repetitive word patterns |
| `--no_cache` | `False` | Disables autoregressive KV caching |

Example with custom sampling:
```bash
python generate.py --prompt "The secret to happiness is" --temperature 0.7 --top_k 50 --repetition_penalty 1.25 --max_new_tokens 60
```

---

## 🧪 Automated Test Suite (12 Tests)

The repository includes a comprehensive 12-test automated verification suite that validates mathematical correctness, causal boundary enforcement, KV-cache consistency, and gradient isolation:

```bash
python -m unittest tests/test_sliding_window_gpt2.py -v
```

### Verified Test Cases:
1. `test_01_model_initialization`: Random weight initialization and configuration integrity.
2. `test_02_gpt2_architecture_verification`: Exact preservation of QKV projections, LayerNorm, and embeddings.
3. `test_03_sliding_window_connectivity`: Verification that attention outside window $W$ is strictly zero.
4. `test_04_causal_masking`: Verifies strict upper-triangular causality (zero future token attention).
5. `test_05_no_future_token_leakage`: Verifies zero gradient leakage from future tokens.
6. `test_06_window_boundary_verification`: Exact boundary verification ($i - W + 1$ attended, $i - W$ zero).
7. `test_07_full_window_equivalence`: Verifies bit-for-bit equivalence with standard GPT-2 when $L \le W$.
8. `test_08_forward_and_backward_propagation`: Gradient flow and backpropagation stability.
9. `test_09_training_smoke_test`: Verifies multi-step loss decrease on dummy tokens.
10. `test_10_checkpoint_save_and_reload`: Verifies state dict persistence and reload parity.
11. `test_11_kv_cache_verification`: Verifies autoregressive generation with KV cache strictly matches non-cached forward pass.
12. `test_12_autoregressive_generation`: Verifies end-to-end multi-step token generation.

---

## 🏋️ Optional: Re-Training from Scratch

If you want to train your own weights from scratch:

### 1. Build the Dataset Cache
Downloads and tokenizes shards from `nampdn-ai/tiny-webtext`:
```bash
python data_pipeline.py --num_samples 50000 --block_size 128
```

### 2. Launch Training
```bash
python train.py \
    --n_layer 12 \
    --n_head 12 \
    --n_embd 768 \
    --sliding_window 128 \
    --block_size 128 \
    --batch_size 16 \
    --grad_accum 4 \
    --lr 5e-4 \
    --max_steps 25000 \
    --eval_interval 250 \
    --save_interval 1000
```

---

## 📁 Repository Structure

```
├── final_model/               # Pre-trained sharded model weights & configs (ready-to-run)
│   ├── model-00001-of-00004.safetensors
│   ├── model-00002-of-00004.safetensors
│   ├── model-00003-of-00004.safetensors
│   ├── model-00004-of-00004.safetensors
│   ├── model.safetensors.index.json
│   ├── config.json
│   ├── generation_config.json
│   ├── tokenizer.json
│   └── tokenizer_config.json
├── transformers_repo/         # Local modified Transformers package
│   └── src/transformers/models/gpt2/
│       ├── configuration_gpt2.py  # GPT2Config with sliding_window
│       └── modeling_gpt2.py       # GPT2Attention with Causal SWA
├── generate.py                # Autoregressive generation script (CLI & interactive)
├── train.py                   # Pre-training script with AdamW, cosine schedule & mixed precision
├── data_pipeline.py           # Streaming dataset downloader, tokenizer & caching
├── tests/
│   └── test_sliding_window_gpt2.py # Complete 12-test automated unit test suite
├── requirements.txt           # Python dependencies
├── .gitignore                 # Ignore patterns (keeps checkpoints/cache local, tracks model)
└── README.md                  # Documentation and execution guide
```

---

## 📄 License
This project is licensed under the Apache 2.0 License.
