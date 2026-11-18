import os
import sys
import argparse
import torch
import torch.nn.functional as F

# Ensure local transformers repo is imported
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
SRC_PATH = os.path.join(REPO_ROOT, "transformers_repo", "src")
if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)

from transformers.models.gpt2 import GPT2Config, GPT2LMHeadModel
from transformers import GPT2Tokenizer, DynamicCache


def load_model_and_tokenizer(model_path="./final_model", checkpoint_path=None, device=None):
    """
    Loads GPT-2 with Sliding Window Attention from directory or checkpoint.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    print(f"[Device] Generation running on: {device}")
    if device.type == "cuda":
        print(f"[Device] GPU: {torch.cuda.get_device_name(0)}")
    if os.path.exists(os.path.join(model_path, "tokenizer.json")):
        tokenizer = GPT2Tokenizer.from_pretrained(model_path)
    else:
        tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f"[Model] Loading weights from checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        config_dict = checkpoint["config"]
        config = GPT2Config.from_dict(config_dict)
        model = GPT2LMHeadModel(config)
        model.load_state_dict(checkpoint["model_state_dict"])
    elif os.path.exists(model_path):
        print(f"[Model] Loading model from directory: {model_path}")
        model = GPT2LMHeadModel.from_pretrained(model_path)
    else:
        raise FileNotFoundError(f"Neither {model_path} nor {checkpoint_path} found!")

    model.to(device)
    model.eval()
    return model, tokenizer


def generate(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 50,
    temperature: float = 0.8,
    top_k: int = 40,
    repetition_penalty: float = 1.25,
    min_length: int = 10,
    use_cache: bool = True,
    device: str = None,
):
    """
    Autoregressively generate text token-by-token using Causal Sliding Window Attention and KV cache.
    """
    if device is None:
        device = next(model.parameters()).device
    else:
        device = torch.device(device)
    model.eval()
    
    # Tokenize input prompt
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    prompt_len = input_ids.shape[1]

    # Verify sliding window attention is active in the model
    window_size = getattr(model.config, "sliding_window", None)
    print(f"\n[Generation] Sliding Window Attention Active: W={window_size}")
    print(f"[Generation] Prompt: \"{prompt}\" ({prompt_len} tokens)")

    past_key_values = DynamicCache() if use_cache else None
    generated_ids = input_ids.clone()

    with torch.no_grad():
        # First step: process prompt
        if use_cache:
            outputs = model(input_ids, past_key_values=past_key_values, use_cache=True)
            next_token_logits = outputs.logits[:, -1, :].clone()
        else:
            outputs = model(generated_ids)
            next_token_logits = outputs.logits[:, -1, :].clone()

        # Autoregressive decoding loop
        for step in range(max_new_tokens):
            # Apply repetition penalty
            if repetition_penalty != 1.0:
                for token_id in set(generated_ids[0].tolist()):
                    if next_token_logits[0, token_id] > 0:
                        next_token_logits[0, token_id] /= repetition_penalty
                    else:
                        next_token_logits[0, token_id] *= repetition_penalty

            # Prevent premature EOS if min_length is set
            if step < min_length and tokenizer.eos_token_id is not None:
                next_token_logits[0, tokenizer.eos_token_id] = -float("Inf")

            # Apply temperature
            if temperature > 0.0:
                logits = next_token_logits / temperature
                # Apply top-k filtering
                if top_k > 0:
                    top_k_val = min(top_k, logits.size(-1))
                    indices_to_remove = logits < torch.topk(logits, top_k_val)[0][..., -1, None]
                    logits[indices_to_remove] = -float("Inf")
                
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                # Greedy decoding
                next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)

            # Append to generated sequence
            generated_ids = torch.cat([generated_ids, next_token], dim=-1)

            # Check for EOS token
            if next_token.item() == tokenizer.eos_token_id and step >= min_length:
                break

            # Forward next token
            if use_cache:
                outputs = model(next_token, past_key_values=past_key_values, use_cache=True)
                next_token_logits = outputs.logits[:, -1, :].clone()
            else:
                outputs = model(generated_ids)
                next_token_logits = outputs.logits[:, -1, :].clone()

    generated_text = tokenizer.decode(generated_ids[0].tolist(), skip_special_tokens=True)
    completion_text = tokenizer.decode(generated_ids[0][prompt_len:].tolist(), skip_special_tokens=True)
    
    return {
        "full_text": generated_text,
        "completion": completion_text,
        "total_tokens": generated_ids.shape[1],
        "new_tokens": generated_ids.shape[1] - prompt_len,
        "sliding_window": window_size,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate text autoregressively with GPT-2 Sliding Window Attention.")
    parser.add_argument("--prompt", type=str, default="Artificial intelligence and sliding window attention", help="Input prompt")
    parser.add_argument("--model_path", type=str, default="./final_model", help="Path to saved model")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to checkpoint .pt")
    parser.add_argument("--max_new_tokens", type=int, default=40, help="Tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature (0 for greedy)")
    parser.add_argument("--top_k", type=int, default=40, help="Top-k filtering parameter")
    parser.add_argument("--repetition_penalty", type=float, default=1.3, help="Repetition penalty (1.0 for none)")
    parser.add_argument("--sliding_window", type=int, default=None, help="Override sliding window size W (e.g. 256, 512)")
    parser.add_argument("--no_cache", action="store_true", help="Disable KV caching")
    parser.add_argument("--interactive", action="store_true", help="Launch interactive prompt loop")
    args = parser.parse_args()

    model, tokenizer = load_model_and_tokenizer(
        model_path=args.model_path,
        checkpoint_path=args.checkpoint,
    )
    if args.sliding_window is not None:
        model.config.sliding_window = args.sliding_window

    if args.interactive:
        print("\n" + "="*60)
        print("INTERACTIVE GENERATION (Type 'exit' or 'quit' to end)")
        print("="*60)
        while True:
            try:
                user_prompt = input("\nEnter prompt > ").strip()
                if not user_prompt:
                    continue
                if user_prompt.lower() in ["exit", "quit", "q"]:
                    print("Exiting.")
                    break
                result = generate(
                    model=model,
                    tokenizer=tokenizer,
                    prompt=user_prompt,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    repetition_penalty=args.repetition_penalty,
                    use_cache=not args.no_cache,
                )
                print(f"\nCompletion:\n{result['completion']}")
            except (KeyboardInterrupt, EOFError):
                print("\nExiting.")
                break
    else:
        result = generate(
            model=model,
            tokenizer=tokenizer,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            repetition_penalty=args.repetition_penalty,
            use_cache=not args.no_cache,
        )
        print("\n" + "="*60)
        print("AUTOREGRESSIVE GENERATION RESULT:")
        print("="*60)
        print(f"Generated Text:\n{result['full_text']}")
        print(f"\nCompletion Only:\n{result['completion']}")
        print("="*60)
        print(f"Stats: {result['new_tokens']} new tokens generated, Total sequence length: {result['total_tokens']}")

