# Viva Preparation & Code Walkthrough Guide
**Project:** Modifying GPT-2 Small with Causal Sliding Window Attention (SW-A) & Empirical Evaluation vs. Standard Multi-Head Attention (MHA)  
**Hardware / Software:** NVIDIA GeForce RTX 4070 (11.99 GB VRAM) | Intel Core i9-14900K | 64 GB RAM | PyTorch 2.14.1+cu126 (`bfloat16`) | Hugging Face Transformers v5.17.0  
**Companion Reports:** [comprehensive_report.tex](file:///c:/Users/Nakul/Desktop/LLM/evaluation/report/comprehensive_report.tex) | [comparative_analysis.pdf](file:///c:/Users/Nakul/Desktop/LLM/evaluation/report/comparative_analysis.pdf)

---

## 1. Ready-to-Speak Summaries (Start Your Viva Strong)

### 30-Second Elevator Pitch
> "In standard GPT-2, every token uses Multi-Head Causal Self-Attention (MHA) to attend to every previous token, which costs $\mathcal{O}(n^2)$ attention compute and $\mathcal{O}(n)$ KV-cache memory. We modified Hugging Face's GPT-2 implementation to use **Causal Sliding Window Attention (SW-A)**—restricting each token to its $W$ most recent tokens ($0 \le p_i - j < W$)—without changing GPT-2's 12-layer/12-head/768-hidden topology or parameter count (`125.23M` at `n_positions=2048`). We proved that naive dense masking actually slows down the GPU and saves zero FLOPs, then engineered **Block-Chunked Fused SDPA + Rolling KV Caching**, which cuts real FLOPs by **17.93%–20.58%** at $L=2048$, runs **53% faster in prefill** and **5.03× faster in training** than Eager MHA, saves **5.93 GB** of training VRAM, and trains cleanly for 25,000 steps (`204.8M` tokens) down to **71.96 perplexity** at $L=512$."

---

## 2. Basic Concepts You Must Know Cold

### 2.1 How GPT-2 Works (Language Modeling Basics)
1. **Tokenization (BPE):** Text is split into subword IDs using GPT-2's Byte-Pair Encoding tokenizer (`vocab_size = 50,257`, `<|endoftext|> = 50256`).
2. **Embeddings:** Each token ID maps to a 768-dimensional meaning vector (`wte`), and its position index (`0, 1, ..., L-1`) maps to a 768-dimensional position vector (`wpe`). The model adds them: `hidden = wte(input_ids) + wpe(position_ids)`.
3. **12 Transformer Blocks (`GPT2Block`):** Each block has two residual sub-layers with Pre-LayerNorm:
   * `hidden = hidden + Attention(ln_1(hidden))` — lets tokens exchange information across positions.
   * `hidden = hidden + MLP(ln_2(hidden))` — expands $768 \to 3{,}072 \to 768$ with `gelu_new` independently per token to transform features.
4. **Prediction Head (`lm_head`) & Weight Tying:** Projects the final 768-dim vector back to 50,257 vocabulary logits. Its matrix shares the exact same weights as `wte` (`tie_word_embeddings=True`), saving $50{,}257 \times 768 \approx 38.6\text{M}$ parameters.
5. **Next-Token Cross-Entropy Loss & Perplexity:** During training, `labels` are shifted internally (`logits[:, :-1]` predicts `labels[:, 1:]`).
   * **Loss (NLL):** $-\log P(\text{true next token})$.
   * **Perplexity ($\text{PPL} = \exp(\text{Loss})$):** Effective number of equally likely words the model is torn between. Lower is better!

### 2.2 Attention Formula & Multi-Head Attention (MHA)
Each layer splits the 768-dim hidden vector into **$H = 12$ parallel heads**, each of dimension $d_k = 768 / 12 = 64$.
$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}} + M\right) V$$
* **$Q$ (Query):** "What context am I looking for right now?"
* **$K$ (Key):** "What kind of information do I contain?"
* **$V$ (Value):** "The actual content vector I will pass along if attended to."
* **$\sqrt{d_k} = 8$:** Prevents dot products from growing too large and pushing softmax into tiny-gradient saturation.
* **$M$ (Causal Mask):** Sets future positions ($j > p_i$) to $-\infty$ so token $i$ cannot cheat by peeking ahead.

### 2.3 Prefill vs. Decode & KV Cache
Generation has two distinct phases:
1. **Prefill:** Reading the whole prompt (length $L$) in one parallel pass. Matrix sizes depend on $L$.
2. **Decode:** Generating new tokens **one by one** ($q_{\text{len}} = 1$). Without a **KV Cache**, every new token would recompute $K$ and $V$ for all prior tokens. With KV caching (`use_cache=True`), we save previous $K, V$ tensors and only compute $Q, K, V$ for the 1 newest token.

### 2.4 Critical Distinction: $W$ vs. `block_size` vs. `n_positions` (Very Common Viva Question!)
| Term | Value in Our Final Model | Meaning |
|---|---|---|
| **Sliding Window Size ($W$)** | `256` (also tested `128`) | Attention span **per layer**: token at $p_i$ directly attends only to keys $j$ where $0 \le p_i - j < W$. |
| **Training Block Size (`block_size`)** | `512` (legacy was `256`) | Fixed chunk length of text fed into the model during each training forward pass. |
| **Max Context Window (`n_positions`)** | `2048` (stock GPT-2 is `1024`) | Physical table height of learned position embeddings `wpe` (`2048 x 768`). Hard upper limit before `IndexError`. |

* **Why can SW-A understand more than $W$ tokens?** Because 12 layers are stacked sequentially! Layer 1 sees $W$ tokens back, Layer 2 attends to Layer 1 outputs (reaching $2W$ back), and theoretically 12 layers span $12 \times W$ tokens—though information decays with hops.

### 2.5 GPU Efficiency Terms
* **SDPA (`F.scaled_dot_product_attention`):** PyTorch's fused CUDA kernel dispatcher (uses FlashAttention / Memory-Efficient Attention) that computes tiled attention directly in fast on-chip **SRAM**, never storing the big $n \times n$ matrix in slow HBM VRAM during forward pass.
* **Eager Attention:** Standard step-by-step PyTorch ops (`matmul` $\to$ allocate $n \times n$ matrix in VRAM $\to$ `where` $\to$ `softmax` $\to$ `matmul`).
* **`bfloat16` (Brain Float 16):** Uses 1 sign + 8 exponent + 7 mantissa bits. Same huge numeric range as FP32 (very stable for training!) at half the memory (`2 bytes/param`).
* **Windows WDDM Paging:** On Windows, when GPU usage exceeds physical VRAM (`11.99 GB` on RTX 4070), Windows spills tensors over PCIe to slow system RAM—causing the **5× slowdown** we saw in Eager MHA training at `B=8, L=1024`.

---

## 3. All 4 Architectures Compared & Exact Parameters

### 3.1 Attention Patterns Visually
```text
Original MHA (Full Triangle)     Legacy SW-A (Dense Masked)       Upgraded SW-A (Block-Chunked)
[x . . . . .]                    [x . . . . .]  (STILL computes   Chunk 0: [W x W] causal SDPA
[x x . . . .]                    [x x . . . .]   full L x L,      Chunk k: [W x (2W-1)] SDPA
[x x x . . .]                    [x x x . . .]   zeros outside     (Never touches blocks
[x x x x . .]                    [- x x x . .]   W afterward!)     outside the window!)
[x x x x x .]                    [- - x x x .]
[x x x x x x]                    [- - - x x x]
Compute: O(n^2)                  Compute: STILL O(n^2)!           Compute: TRUE O(n * W)
```

### 3.2 Side-by-Side Comparison of the 4 Variants
1. **Original GPT-2 (MHA -- SDPA):** Global Transformers v5.17.0, `_attn_implementation="sdpa"`. Fastest single CUDA kernel, global context, quadratic attention FLOPs, unbounded $O(n)$ KV cache.
2. **Original GPT-2 (MHA -- Eager):** Global Transformers v5.17.0, `_attn_implementation="eager"`. Unfused PyTorch math, allocates full $n \times n$ score tensor in VRAM, spills VRAM badly at $B=8, L=1024$.
3. **Legacy Dense-Masked Eager SW-A (`W=128`):** Our first prototype (archived in `evaluation/results/legacy_dense_masked/`). Computed full $QK^T$ first, then created index masks inside all 12 layers using `arange` + `where` + `nan_to_num`, bypassed SDPA, and used unbounded `DynamicCache`. Saved 0% FLOPs and ran slower than Eager MHA.
4. **Upgraded Block-Chunked Fused SDPA + Rolling-Cache SW-A (`W=128` and `W=256`):** Current `transformers_repo`. Uses `unfold`-based chunked SDPA during prefill/training (`O(n*W)` math & memory) and `DynamicSlidingWindowLayer` during decode (`O(W)` cache memory), saving real FLOPs and beating Eager MHA dramatically.

### 3.3 Exact Parameter Count Proof (Why It Sums to `124,439,808` / `125,226,240`)
In GPT-2 Small (`n_layer=12, n_head=12, n_embd=768, vocab_size=50257, n_inner=3072`):

| Component | Tensor Shape(s) | Exact Parameter Formula | Count (`n_pos=1024`) | Count (`n_pos=2048`) |
|---|---|---|---:|---:|
| Token Embed `wte` (`lm_head` tied) | `(50257, 768)` | $50{,}257 \times 768$ | 38,597,376 | 38,597,376 |
| Position Embed `wpe` | `(n_pos, 768)` | $n_{\text{positions}} \times 768$ | 786,432 | 1,572,864 |
| `ln_1` ($\times 12$ layers) | weight `(768)` + bias `(768)` | $12 \times 1{,}536$ | 18,432 | 18,432 |
| Attention `c_attn` ($\times 12$) | weight `(768, 2304)` + bias `(2304)` | $12 \times (1{,}769{,}472 + 2{,}304)$ | 21,261,312 | 21,261,312 |
| Attention `c_proj` ($\times 12$) | weight `(768, 768)` + bias `(768)` | $12 \times (589{,}824 + 768)$ | 7,087,104 | 7,087,104 |
| `ln_2` ($\times 12$ layers) | weight `(768)` + bias `(768)` | $12 \times 1{,}536$ | 18,432 | 18,432 |
| MLP `c_fc` ($\times 12$) | weight `(768, 3072)` + bias `(3072)` | $12 \times (2{,}359{,}296 + 3{,}072)$ | 28,348,416 | 28,348,416 |
| MLP `c_proj` ($\times 12$) | weight `(3072, 768)` + bias `(768)` | $12 \times (2{,}359{,}296 + 768)$ | 28,320,768 | 28,320,768 |
| Final `ln_f` | weight `(768)` + bias `(768)` | $1{,}536$ | 1,536 | 1,536 |
| **TOTAL** | — | — | **124,439,808** | **125,226,240** |

*Notice: Setting `sliding_window=128` or `256` adds **ZERO** learnable weight parameters! Only expanding `n_positions` from `1024` to `2048` adds `786,432` positional embedding parameters.*

---

## 4. File-by-File Code Walkthrough (Explain Exactly How We Built It)

### File 1: [configuration_gpt2.py](file:///c:/Users/Nakul/Desktop/LLM/transformers_repo/src/transformers/models/gpt2/configuration_gpt2.py#L78-L105)
* **What changed:** Added `sliding_window: int | None = 256` inside the `@strict class GPT2Config(PreTrainedConfig)`.
* **Why `@strict` matters:** In Transformers v5.17.0, `@strict` rejects unknown keyword args unless defined as dataclass fields—and defining `sliding_window` also causes Hugging Face's `DynamicCache(config=config)` to automatically select `DynamicSlidingWindowLayer` instead of regular `DynamicLayer`!

### File 2: [modeling_gpt2.py](file:///c:/Users/Nakul/Desktop/LLM/transformers_repo/src/transformers/models/gpt2/modeling_gpt2.py#L53-L256)
Walk the examiner cleanly through these exact functions:

1. **`_get_full_chunk_swa_mask(window_size, device)` (Lines 56–65):**
   * Precomputes and caches a tiny `(1, 1, W, 2W-1)` boolean causal window mask per `(window_size, device)` in `_CHUNK_SWA_MASK_CACHE` so we don't allocate new index tensors on every layer/step.
   * For query row `r` inside chunk `c`, local index spans `W-1 .. 2W-2` against `2W-1` keys covering `[c*W - (W-1), ..., c*W + W - 1]`. Keeping `0 <= qi - ki < W` gives the exact sliding window trapezoid!

2. **`_chunked_swa_sdpa(query, key, value, window_size, dropout_p, scaling)` (Lines 68–174):**
   Handles 4 cases seamlessly:
   * **Case A — Single-token Decode (`q_len == 1`, Lines 85–92):** Slices `key[:, :, -window_size:, :]` and `value` so at most $W$ keys are used, then calls fused `F.scaled_dot_product_attention(..., is_causal=False)`. Fast & constant memory!
   * **Case B — Short Sequence (`past_seen == 0` and `k_len <= window_size`, Lines 95–99):** All tokens fit inside one window, so SW-A is identical to normal causal attention (`F.scaled_dot_product_attention(..., is_causal=True)`).
   * **Case C — Vectorized Block-Chunked Prefill/Training (`past_seen == 0`, `q_len > W`, Lines 102–153):**
     * **Chunk 0 (`[0 : W]`):** Pure causal SDPA (`is_causal=True`).
     * **Full Middle Chunks (`[W : W + n_full * W]`):** Uses PyTorch zero-copy `key[:, :, 1:q_end, :].unfold(-2, 2*W - 1, W)` to batch all `n_full` chunks together into `(B * n_full, H, W, head_dim)` queries and `(B * n_full, H, 2W - 1, head_dim)` keys/values, executing **one batched fused SDPA call** with `local_mask`!
     * **Tail Remainder (`tail_start < q_len`):** Handles leftover tokens cleanly when `q_len` is not divisible by `W`.
   * **Case D — Multi-token Continuation (`past_seen > 0, q_len > 1`, Lines 156–174):** Loops in $W$-sized chunks over remaining queries.

3. **`eager_attention_forward(...)` (Lines 177–255):**
   * Checks `need_weights = bool(output_attentions or (collector is not None and "attentions" in collector))`.
   * If `not need_weights` and `not is_cross_attention` and `attention_mask is None` and `window_size > 0`: routes directly to `_chunked_swa_sdpa(...)`.
   * Otherwise falls back to our explicit masked eager matrix multiply (`0 <= q_indices - k_indices < window_size`), guaranteeing exact compatibility whenever attention maps or custom padding masks are needed.

4. **`GPT2Attention.forward(...)` (Lines 342–422) & `GPT2Model.forward(...)` (Lines 757–819):**
   * Notice in `GPT2Attention.forward` (Lines 399–416), we call `eager_attention_forward` directly instead of `ALL_ATTENTION_FUNCTIONS` so unmodified SDPA can never bypass SW-A.
   * Notice in `GPT2Model.forward` (Lines 759, 768–773): `DynamicCache(config=self.config)` creates rolling `DynamicSlidingWindowLayer` objects. Even though each layer trims old keys past `W - 1`, its `cumulative_length` still counts total seen tokens—so `position_ids` (`arange + past_seen_tokens`) still indexes `self.wpe` accurately!

### File 3: [data_pipeline.py](file:///c:/Users/Nakul/Desktop/LLM/data_pipeline.py)
* Uses Hugging Face dataset `nampdn-ai/tiny-webtext` (**69 training Parquet shards**, `~2.276M` documents; **1 validation shard**, `39,194` documents).
* `StreamingTinyWebTextDataset` reads column `"human"` cleanly in chunks, filters short snippets (`len > 40`), tokenizes in batches, appends `<|endoftext|>`, and packs continuous tokens into exact `block_size` windows (`512` in final training) with **zero padding waste**.

### File 4: [train.py](file:///c:/Users/Nakul/Desktop/LLM/train.py)
* Optimizer: `AdamW` with **weight decay `0.05` only on 2D+ weight matrices** (`param.dim() >= 2`), `0.0` decay on 1D biases and LayerNorm weights (`betas=(0.9, 0.95)`).
* Schedule: Linear warmup (`100` steps) + Cosine decay down to `10%` minimum LR (`min_lr_ratio=0.1`).
* Training loop: Mixed precision `torch.autocast(..., dtype=torch.bfloat16)`, gradient accumulation (`grad_accum=2` on `batch_size=8` $\to$ `16` sequences $\times$ `512` tokens = `8,192 tokens/step` $\times$ `25,000` steps = **`204.8M tokens`**), gradient clipping at `1.0`, periodic validation on the true validation shard, best-checkpoint saving, and final `bfloat16` safetensors export sharded with `max_shard_size="85MB"`.

### File 5: [generate.py](file:///c:/Users/Nakul/Desktop/LLM/generate.py)
* Prepends `transformers_repo/src` to `sys.path` first, loads `./final_model`, maintains KV cache (`use_cache=True`), applies repetition penalty (`1.3`), temperature (`0.8`), and Top-$k$ filtering (`40`) to decode text interactively or from `--prompt`.

### File 6: [benchmark.py](file:///c:/Users/Nakul/Desktop/LLM/evaluation/scripts/benchmark.py) & [evaluate_quality.py](file:///c:/Users/Nakul/Desktop/LLM/evaluation/scripts/evaluate_quality.py)
* **Why subprocess isolation?** Both the unmodified global `transformers` (for Original MHA SDPA/Eager) and local `transformers_repo` (for SW-A) have the package name `transformers`. Running each variant in a clean subprocess prevents Python module collision and guarantees a clean CUDA allocator.
* Benchmarks run **3 warmup iterations** (excluded), call `torch.cuda.synchronize()` before and after timing, reset CUDA peak stats per config, and repeat **5 trials** for Mean $\pm$ SD and Welch's $t$-tests.

### File 7: [tests/test_sliding_window_gpt2.py](file:///c:/Users/Nakul/Desktop/LLM/tests/test_sliding_window_gpt2.py)
* Contains **12 unit tests** (`12/12 OK` in `0.356s`) verifying: parameter finiteness, layer structure, **zero attention weights outside $W$ and zero future attention (`test_03`, `test_04`, `test_06`)**, **strict zero future-token gradient leakage (`test_05`)**, bit-exact equivalence to standard GPT-2 when `L <= W` (`test_07`), KV-cache vs. full-forward parity, and save/reload integrity.

---

## 5. Key Numbers Cheat-Sheet (Memorize These for the Viva!)

| Category | Exact Result to Cite |
|---|---|
| **Parameters** | `124,439,808` (`n_pos=1024`) / `125,226,240` (`n_pos=2048`) — **0% change** from SW-A |
| **FLOPs (`L=2048`)** | MHA: `660.61 G` $\to$ SW-A $W=256$: **`542.16 G` (-17.93%)** \| SW-A $W=128$: **`524.64 G` (-20.58%)** |
| **Prefill (`L=2048`)** | Eager: `42.46 ms`, Legacy SW-A: `47.40 ms` $\to$ Upgraded $W=256$: **`19.88 ms` (+53.2% vs Eager)** (SDPA: `18.37 ms`) |
| **Decode (`L=2048`)** | Eager: `130.22 tok/s` $\to$ $W=256$: **`154.53 tok/s` (+18.7%, $p=0.007$)** vs. SDPA: `159.02 tok/s` ($p=0.568$, tie) |
| **Decode VRAM (`L=2048`)** | Eager: `531.72 MB`, Legacy SW-A: `557.16 MB` $\to$ $W=256$: **`390.25 MB` (-26.6% vs Eager)** (matches SDPA `390.12 MB`) |
| **Train Step (`B=8, L=1024`)** | Eager: `5,926.8 ms` (`19.2 GB`) $\to$ $W=256$: **`1,177.9 ms` (`13.3 GB`)** = **5.03× faster, -5.93 GB saved** |
| **Zero-Shot Quality (`W=256`)** | $L \le 256$: exact match to `gpt2` (`71.13` at 128, `61.94` at 256). At `L=512`: `195.36` vs. `W=128`'s `897.18` (**-78.2% PPL**) |
| **25k Training (`final_model`)** | `25,000` steps (`2.75h`, `204.8M` tok), best val PPL **`72.18`** (step `24,500`), eval at `L=512`: **`71.96` PPL** (`32.08%` Top-1) |

---

## 6. Top 15 Probable Viva Questions & Sharp Answers

1. **Q: Why did your first SW-A prototype run *slower* than original GPT-2 even though SW-A is supposed to be $O(n \cdot W)$?**  
   **A:** Because masking a dense $n \times n$ matrix in eager PyTorch with `torch.where` still computes all $n^2$ dot products *before* throwing away entries outside the window, plus it launches extra mask kernels in all 12 layers and blocks FlashAttention/SDPA. Replacing that with `_chunked_swa_sdpa` (`unfold` + fused SDPA) and `DynamicSlidingWindowLayer` fixed it and saved 17.93%–20.58% real FLOPs.

2. **Q: How does `_chunked_swa_sdpa` save FLOPs without writing a custom CUDA kernel?**  
   **A:** Using PyTorch's zero-copy `.unfold(-2, 2*W - 1, W)`, each $W$-token query chunk only sees a slice of $2W-1$ keys/values inside `F.scaled_dot_product_attention`. Blocks earlier than $W$ steps ago are literally never passed into the matrix multiply, so hardware MAC operations drop proportionally when $L > W$.

3. **Q: Why did you need `_get_full_chunk_swa_mask` of size `(W, 2W-1)` instead of `is_causal=True` for middle chunks?**  
   **A:** For Chunk 0 (`[0:W]`), `is_causal=True` is exact. For Chunk $k \ge 1$, the first token in the chunk can look back $W-1$ tokens into Chunk $k-1$, while later tokens in Chunk $k$ must slide forward with the window—forming a shifted trapezoid inside `[W x (2W-1)]`, not a simple lower triangle.

4. **Q: During decode, `DynamicSlidingWindowLayer` evicts old keys past `W-1`. Doesn't that break positional embeddings (`wpe`)?**  
   **A:** No! `DynamicSlidingWindowLayer` tracks `cumulative_length` separately from tensor length `keys.shape[-2]`. So `past_key_values.get_seq_length()` returns the true global token index (e.g., 1,500) even when only 255 keys remain in VRAM, keeping `wpe[position_ids]` 100% accurate.

5. **Q: Why does PyTorch's `Original SDPA` still slightly beat Block-Chunked SW-A in prefill wall-clock speed (`18.37 ms` vs. `19.88 ms` at `L=2048`) even though SW-A executes 18% fewer FLOPs?**  
   **A:** `Original SDPA` launches **one single fused FlashAttention kernel** per layer, whereas our pure-PyTorch `unfold` + Chunk 0 + chunked SDPA launches multiple smaller kernels and left-side bookkeeping. At $L=2{,}048$ on a fast RTX 4070, Python/kernel-launch overhead offsets the 18% FLOP reduction. With a custom SRAM sliding-window CUDA kernel (or at $L \ge 4096$), SW-A pulls ahead in wall-clock time too.

6. **Q: Why did total forward FLOPs drop only ~18–21% at `L=2048` instead of $8\times$?**  
   **A:** Attention scores ($QK^T + PV$) are only ~11.7% of total GPT-2 Small FLOPs at `L=2048`! The other **~88.3%** comes from linear projections (`c_attn`, `c_proj`) and the $768 \to 3072 \to 768$ MLP (`O(n * d^2)`), which do not shrink when attention becomes local.

7. **Q: Why did training at `B=8, L=1024` make Original Eager take 5.9 seconds per step?**  
   **A:** Saving dense `(8, 12, 1024, 1024)` attention score matrices and softmax intermediates across 12 layers pushed peak VRAM to **19.24 GB**, exceeding the RTX 4070's **11.99 GB** physical VRAM and triggering Windows WDDM host-RAM paging. Chunked SW-A avoided storing full $1024 \times 1024$ maps and dropped VRAM to **13.32 GB**, running **5.03× faster**.

8. **Q: Why did changing `sliding_window` from 128 to 256 actually make inference *faster* (`19.88 ms` vs `24.39 ms` at `L=2048`)?**  
   **A:** Fewer chunks! `L=2048` splits into only **8 chunks** when `W=256` versus **16 chunks** when `W=128`, cutting chunk-unfolding and tensor reshaping overhead in half—while also doubling short-context accuracy.

9. **Q: Look at `quality_results.csv`—why did your old Legacy `W=128` 25k model get PPL `41.87` at `L=256`, while your new single-run `W=256` 25k model got PPL `75.50` at `L=256` (`71.96` at `L=512`)?**  
   **A:** Two clean, honest reasons: (1) The legacy checkpoint had accumulated multiple resumed training phases over revisited shards (~2 epochs total), whereas the new `W=256` model trained cleanly in a **single fresh Epoch 1 run** (`204.8M` tokens out of ~2.27M docs); and (2) `grad_accum` was `2` vs. earlier multi-stage runs with larger effective token exposure. However, look at the scaling curve: legacy `W=128` degraded past `L=256` (`41.87 -> 64.45 -> 74.38`), whereas new `W=256` improves steadily up to `L=512` (`82.77 -> 75.50 -> 71.96`).

10. **Q: Why did your new 25k model jump from `71.96` PPL at `L=512` to `231.61` PPL at `L=1024`?**  
    **A:** Because training used `block_size=512`. That means position embeddings `wpe[0..511]` were trained across all 25,000 steps, while **`wpe[512..1023]` remained untouched random initialization** (`std=0.02`). Any model using learned absolute embeddings will fail above its training `block_size` unless trained with mixed longer blocks or Rotary Position Embeddings (RoPE).

11. **Q: Why did SW-A match `Original GPT-2` bit-for-bit at `L=128` (for `W=128`) and `L=256` (for `W=256`)?**  
    **A:** When sequence length $L \le W$, the sliding-window condition $p_i - j < W$ is trivially satisfied for *every* causal token pair $(p_i, j)$ ($0 \le p_i - j \le L-1 < W$). No tokens are truncated, so SW-A is mathematically identical to standard causal MHA.

12. **Q: How did you verify that zero information leaks across the window boundary or from future tokens?**  
    **A:** Using multiple unit tests in `tests/test_sliding_window_gpt2.py`: `test_03` and `test_06` check every head's attention probabilities directly—confirming exact `0.0` at both future tokens (`j > i`) and past tokens beyond the cutoff (`i - j >= W`, specifically `(i - W) == 0.0` while `(i - W + 1) > 0.0`)—and `test_05` verifies via backpropagation that future positions (`target_pos + 1:`) have an exact `0.0` gradient norm with respect to earlier token logits. Meanwhile, stacking 12 layers intentionally allows indirect multi-hop information propagation beyond $W$ across deeper layers!

13. **Q: What happens if someone uses your model for generation when `output_attentions=True`?**  
    **A:** Fused SDPA kernels don't return attention probability matrices. In `modeling_gpt2.py`, `need_weights` triggers an automatic fallback from `_chunked_swa_sdpa` to explicit masked `eager_attention_forward`, which returns the exact `(B, H, q_len, k_len)` attention matrix for visualization or debugging.

14. **Q: Why did you separate `Original SDPA` and `Original Eager` baselines?**  
    **A:** Because comparing an unfused prototype against Flash/SDPA confuses *algorithmic complexity* ($O(n^2)$ vs $O(nW)$) with *CUDA kernel engineering*. Having both baselines proves what comes from kernel fusion vs. window sparsity.

15. **Q: Finally, is your SW-A better than MHA?**  
    **A:** **Vs. Unfused Eager MHA:** Yes, strictly superior in latency (+53% prefill, +18.7% decode), training speed (5.03×), VRAM (-5.93 GB training / -141 MB decode), and FLOPs (-17.9%). **Vs. Fused SDPA MHA:** SW-A wins on real executed FLOPs (-17.9%) and ties decode VRAM (`390 MB`) with $O(W)$ rolling cache, while Fused SDPA keeps a small ~3–8% wall-clock lead at $L \le 2048$ and better long-range perplexity. Using FlashAttention-2 sliding windows or RoPE at $L \ge 4096$ would give SW-A the overall win.
