import os
import sys
import unittest
import torch
import torch.nn as nn

# Ensure local transformers is imported first
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_PATH = os.path.join(REPO_ROOT, "transformers_repo", "src")
if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)

import transformers
from transformers.models.gpt2 import GPT2Config, GPT2LMHeadModel, GPT2Model
from transformers.models.gpt2.modeling_gpt2 import GPT2Attention, GPT2Block, GPT2MLP


class TestSlidingWindowGPT2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config_small = GPT2Config(
            vocab_size=1000,
            n_positions=128,
            n_embd=64,
            n_layer=2,
            n_head=4,
            sliding_window=8,
            resid_pdrop=0.0,
            embd_pdrop=0.0,
            attn_pdrop=0.0,
            use_cache=True,
        )

    def test_01_model_initialization(self):
        """Test 1: Model initializes with random weights and correct config."""
        model = GPT2LMHeadModel(self.config_small)
        self.assertIsInstance(model, GPT2LMHeadModel)
        self.assertEqual(model.config.sliding_window, 8)
        self.assertEqual(model.config.n_embd, 64)
        self.assertEqual(model.config.n_head, 4)
        # Check all parameters have finite values
        for name, param in model.named_parameters():
            self.assertTrue(torch.isfinite(param).all(), f"Param {name} has non-finite values")

    def test_02_gpt2_architecture_verification(self):
        """Test 2: Architecture components are intact (QKV, MLP, LayerNorm, Embeddings)."""
        model = GPT2LMHeadModel(self.config_small)
        # Check components
        self.assertTrue(hasattr(model.transformer, "wte"))
        self.assertTrue(hasattr(model.transformer, "wpe"))
        self.assertTrue(hasattr(model.transformer, "drop"))
        self.assertTrue(hasattr(model.transformer, "h"))
        self.assertTrue(hasattr(model.transformer, "ln_f"))
        self.assertTrue(hasattr(model, "lm_head"))
        
        # Check block components
        block = model.transformer.h[0]
        self.assertIsInstance(block, GPT2Block)
        self.assertIsInstance(block.attn, GPT2Attention)
        self.assertIsInstance(block.mlp, GPT2MLP)
        self.assertIsInstance(block.ln_1, nn.LayerNorm)
        self.assertIsInstance(block.ln_2, nn.LayerNorm)

        # Check QKV and proj in attention
        self.assertTrue(hasattr(block.attn, "c_attn"))
        self.assertTrue(hasattr(block.attn, "c_proj"))
        self.assertEqual(block.attn.head_dim, 16)
        self.assertEqual(block.attn.num_heads, 4)

    def test_03_sliding_window_connectivity(self):
        """Test 3: Verify attention weights are strictly zero outside window W."""
        # Use single layer attention
        attn = GPT2Attention(self.config_small)
        attn.eval()
        seq_len = 16
        W = self.config_small.sliding_window  # 8
        hidden = torch.randn(1, seq_len, self.config_small.n_embd)

        output, attn_weights = attn(hidden, output_attentions=True)
        # attn_weights shape: (batch_size, num_heads, seq_len, seq_len)
        weights = attn_weights[0, 0]  # first head: (seq_len, seq_len)

        for i in range(seq_len):
            for j in range(seq_len):
                if j > i:
                    # Future token: must be 0
                    self.assertEqual(weights[i, j].item(), 0.0, f"Future leak at ({i}, {j})")
                elif i - j >= W:
                    # Outside sliding window: must be 0
                    self.assertEqual(weights[i, j].item(), 0.0, f"Window leak at ({i}, {j}), dist={i-j} >= W={W}")
                else:
                    # Inside window: should be positive (for random queries/keys)
                    self.assertGreater(weights[i, j].item(), 0.0, f"Should be attended at ({i}, {j})")

    def test_04_causal_masking(self):
        """Test 4: Strict causality: queries cannot attend to any j > i."""
        model = GPT2LMHeadModel(self.config_small)
        model.eval()
        seq_len = 12
        input_ids = torch.randint(0, 1000, (1, seq_len))
        outputs = model(input_ids, output_attentions=True)
        # Attentions for each layer: (batch, heads, seq_len, seq_len)
        for layer_attn in outputs.attentions:
            for b in range(layer_attn.shape[0]):
                for h in range(layer_attn.shape[1]):
                    weights = layer_attn[b, h]
                    for i in range(seq_len):
                        for j in range(i + 1, seq_len):
                            self.assertEqual(weights[i, j].item(), 0.0)

    def test_05_no_future_token_leakage(self):
        """Test 5: Gradient of token i with respect to token j (j > i) must be zero."""
        model = GPT2LMHeadModel(self.config_small)
        model.train()
        seq_len = 10
        inputs_embeds = torch.randn(1, seq_len, self.config_small.n_embd, requires_grad=True)
        outputs = model(inputs_embeds=inputs_embeds)
        logits = outputs.logits  # (1, seq_len, vocab_size)

        # Compute gradient of logits at position 3 with respect to inputs_embeds
        target_pos = 3
        loss = logits[0, target_pos].sum()
        loss.backward()

        grad = inputs_embeds.grad[0]  # shape (seq_len, n_embd)
        # Gradient for future positions (target_pos + 1 to seq_len - 1) must be strictly 0
        future_grad_norm = grad[target_pos + 1 :].norm().item()
        self.assertEqual(future_grad_norm, 0.0, f"Future token leakage detected! Grad norm: {future_grad_norm}")

    def test_06_window_boundary_verification(self):
        """Test 6: Verify exact boundary: position (i - W + 1) attends, but (i - W) does not."""
        attn = GPT2Attention(self.config_small)
        attn.eval()
        W = 4
        cfg = GPT2Config(
            vocab_size=1000,
            n_positions=128,
            n_embd=64,
            n_layer=1,
            n_head=2,
            sliding_window=W,
            resid_pdrop=0.0,
            attn_pdrop=0.0,
        )
        attn = GPT2Attention(cfg)
        attn.eval()
        seq_len = 8
        hidden = torch.randn(1, seq_len, 64)
        _, weights = attn(hidden, output_attentions=True)
        w = weights[0, 0]

        for i in range(W, seq_len):
            # Inside boundary
            attended_pos = i - W + 1
            self.assertGreater(w[i, attended_pos].item(), 0.0)
            # Outside boundary
            unattended_pos = i - W
            self.assertEqual(w[i, unattended_pos].item(), 0.0)

    def test_07_full_window_equivalence(self):
        """Test 7: When seq_len <= W, SWA output is bit-for-bit identical to standard causal attention."""
        W = 16
        seq_len = 10  # seq_len <= W
        
        cfg_swa = GPT2Config(
            vocab_size=500,
            n_positions=64,
            n_embd=32,
            n_layer=1,
            n_head=2,
            sliding_window=W,
            resid_pdrop=0.0,
            attn_pdrop=0.0,
        )
        cfg_orig = GPT2Config(
            vocab_size=500,
            n_positions=64,
            n_embd=32,
            n_layer=1,
            n_head=2,
            sliding_window=None,  # standard full causal attention
            resid_pdrop=0.0,
            attn_pdrop=0.0,
        )

        torch.manual_seed(42)
        attn_swa = GPT2Attention(cfg_swa)
        torch.manual_seed(42)
        attn_orig = GPT2Attention(cfg_orig)

        attn_swa.eval()
        attn_orig.eval()

        x = torch.randn(2, seq_len, 32)
        out_swa, weights_swa = attn_swa(x, output_attentions=True)
        out_orig, weights_orig = attn_orig(x, output_attentions=True)

        max_out_diff = (out_swa - out_orig).abs().max().item()
        max_weight_diff = (weights_swa - weights_orig).abs().max().item()

        self.assertLess(max_out_diff, 1e-6, f"Outputs differ when seq_len <= W: {max_out_diff}")
        self.assertLess(max_weight_diff, 1e-6, f"Weights differ when seq_len <= W: {max_weight_diff}")

    def test_08_forward_and_backward_propagation(self):
        """Test 8: Forward and backward work smoothly with proper loss computation."""
        model = GPT2LMHeadModel(self.config_small)
        model.train()
        input_ids = torch.randint(0, 1000, (2, 16))
        labels = input_ids.clone()
        outputs = model(input_ids, labels=labels)
        loss = outputs.loss
        self.assertFalse(torch.isnan(loss), "Loss is NaN")
        self.assertGreater(loss.item(), 0.0)

        loss.backward()
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, f"Grad is None for {name}")
                self.assertFalse(torch.isnan(param.grad).any(), f"Grad has NaN for {name}")

    def test_09_training_smoke_test(self):
        """Test 9: Model weights update and loss decreases over multiple optimization steps."""
        model = GPT2LMHeadModel(self.config_small)
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        input_ids = torch.randint(0, 1000, (2, 16))
        labels = input_ids.clone()

        losses = []
        for _ in range(5):
            optimizer.zero_grad()
            outputs = model(input_ids, labels=labels)
            loss = outputs.loss
            losses.append(loss.item())
            loss.backward()
            optimizer.step()

        self.assertLess(losses[-1], losses[0], "Loss did not decrease during smoke test")

    def test_10_checkpoint_save_and_reload(self):
        """Test 10: Model configuration and weights can be saved and reloaded with identical outputs."""
        import tempfile
        import shutil

        model = GPT2LMHeadModel(self.config_small)
        model.eval()
        input_ids = torch.randint(0, 1000, (1, 16))
        with torch.no_grad():
            orig_output = model(input_ids).logits

        tmp_dir = tempfile.mkdtemp()
        try:
            model.save_pretrained(tmp_dir)
            reloaded_model = GPT2LMHeadModel.from_pretrained(tmp_dir)
            reloaded_model.eval()
            self.assertEqual(reloaded_model.config.sliding_window, self.config_small.sliding_window)

            with torch.no_grad():
                reloaded_output = reloaded_model(input_ids).logits

            diff = (orig_output - reloaded_output).abs().max().item()
            self.assertEqual(diff, 0.0, f"Reloaded model outputs differ by {diff}")
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_11_kv_cache_verification(self):
        """Test 11: Generation with KV cache gives identical logits to non-cached forward pass."""
        model = GPT2LMHeadModel(self.config_small)
        model.eval()
        
        # Prompt of length 10
        prompt_ids = torch.randint(0, 1000, (1, 10))
        
        # 1. Full forward pass
        with torch.no_grad():
            full_out = model(prompt_ids)
            full_logits = full_out.logits[:, -1, :]  # next token prediction from prompt

        # 2. Incremental generation with KV cache
        from transformers import DynamicCache
        cache = DynamicCache()
        with torch.no_grad():
            # Pass all prompt tokens to populate cache
            cached_out = model(prompt_ids, past_key_values=cache, use_cache=True)
            cached_logits = cached_out.logits[:, -1, :]

        diff = (full_logits - cached_logits).abs().max().item()
        self.assertLess(diff, 1e-5, f"KV cache prompt logits differ by {diff}")

        # Now generate 3 additional tokens step by step
        curr_ids = prompt_ids
        for step in range(3):
            with torch.no_grad():
                # Non-cached
                out_no_cache = model(curr_ids)
                next_token_no_cache = out_no_cache.logits[:, -1, :].argmax(dim=-1, keepdim=True)

                # Cached
                out_cache = model(curr_ids[:, -1:], past_key_values=cache, use_cache=True)
                next_token_cache = out_cache.logits[:, -1, :].argmax(dim=-1, keepdim=True)

            self.assertEqual(
                next_token_no_cache.item(),
                next_token_cache.item(),
                f"Next token differs at step {step}: {next_token_no_cache.item()} vs {next_token_cache.item()}"
            )
            curr_ids = torch.cat([curr_ids, next_token_cache], dim=-1)

    def test_12_autoregressive_generation(self):
        """Test 12: Autoregressive generation executes and produces valid sequence."""
        model = GPT2LMHeadModel(self.config_small)
        model.eval()
        prompt = torch.tensor([[10, 20, 30]])
        max_new_tokens = 10
        
        # Test greedy generation using model.generate
        out = model.generate(prompt, max_new_tokens=max_new_tokens, pad_token_id=50256)
        self.assertEqual(out.shape[1], prompt.shape[1] + max_new_tokens)
        self.assertTrue((out >= 0).all() and (out < self.config_small.vocab_size).all())


if __name__ == "__main__":
    unittest.main()

