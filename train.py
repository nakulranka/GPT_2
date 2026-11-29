import os
import sys
import time
import math
import json
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Ensure local transformers repo is imported
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
SRC_PATH = os.path.join(REPO_ROOT, "transformers_repo", "src")
if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)

from transformers.models.gpt2 import GPT2Config, GPT2LMHeadModel
from data_pipeline import (
    get_tiny_webtext_dataloaders,
    load_cached_dataloaders,
    get_tokenizer,
)


def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps, min_lr_ratio=0.1):
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        return max(min_lr_ratio, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def create_optimizer(model, weight_decay=0.01, learning_rate=5e-4):
    """
    Configure AdamW with decoupled weight decay for 2D weights and no decay for biases/LayerNorm.
    """
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.dim() >= 2:
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    optim_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=(0.9, 0.95), eps=1e-8)
    return optimizer


def evaluate(model, val_loader, device, max_eval_batches=20):
    """
    Compute validation loss and perplexity on the authentic validation shard.
    """
    model.eval()
    total_loss = 0.0
    total_batches = 0

    with torch.no_grad():
        for i, batch in enumerate(val_loader):
            if i >= max_eval_batches:
                break
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            total_loss += outputs.loss.item()
            total_batches += 1

    avg_loss = total_loss / max(1, total_batches)
    perplexity = math.exp(min(avg_loss, 20.0))
    model.train()
    return avg_loss, perplexity


def save_checkpoint(output_path, model, optimizer, scheduler, step, epoch, best_val_loss, config):
    """
    Save complete training state for seamless resumption.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    state = {
        "step": step,
        "epoch": epoch,
        "best_val_loss": best_val_loss,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "config": config.to_dict(),
    }
    torch.save(state, output_path)
    print(f"[Checkpoint] Saved checkpoint to {output_path} (step {step})")
    sys.stdout.flush()


def train(
    # Model configuration
    n_layer=12,
    n_head=12,
    n_embd=768,
    n_positions=2048,
    sliding_window=256,
    block_size=512,
    # Training hyperparameters
    batch_size=8,
    gradient_accumulation_steps=2,
    learning_rate=5e-4,
    weight_decay=0.01,
    max_steps=2000,
    warmup_steps=100,
    max_grad_norm=1.0,
    eval_interval=100,
    save_interval=250,
    mixed_precision=True,
    full_dataset=True,
    pretrained=False,
    # Directories
    data_dir="./data_cache",
    checkpoint_dir="./checkpoints",
    final_model_dir="./final_model",
    resume_checkpoint=None,
    device_name=None,
):
    print("="*60)
    print("TRAINING PIPELINE: Modified GPT-2 with Sliding Window Attention")
    print("="*60)
    if device_name is None:
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    print(f"[Device] Running on {device}")
    if device.type == "cuda":
        print(f"[Device] GPU: {torch.cuda.get_device_name(0)}")
        print(f"[Device] Total VRAM: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")

    # 1. Load Data
    if full_dataset:
        print("[Data] Initializing streaming pipeline over FULL official Tiny WebText dataset...")
        train_loader, val_loader, tokenizer = get_tiny_webtext_dataloaders(
            batch_size=batch_size,
            block_size=block_size,
        )
        print(f"[Data] Training: Streaming over all 69 parquet shards (~2,276,083 documents)")
        print(f"[Data] Validation batches: {len(val_loader)}")
    else:
        print("[Data] Loading cached dataloaders...")
        train_loader, val_loader = load_cached_dataloaders(cache_dir=data_dir, batch_size=batch_size)
        tokenizer = get_tokenizer()
        print(f"[Data] Training batches: {len(train_loader)}, Validation batches: {len(val_loader)}")

    # 2. Configure GPT-2 Small with SWA
    config = GPT2Config(
        vocab_size=tokenizer.vocab_size,
        n_positions=n_positions,
        n_embd=n_embd,
        n_layer=n_layer,
        n_head=n_head,
        sliding_window=sliding_window,
        resid_pdrop=0.1,
        embd_pdrop=0.1,
        attn_pdrop=0.1,
        use_cache=True,
    )
    if pretrained:
        print("\n[Model] Initializing GPT-2 Small from pretrained weights with Sliding Window Attention:")
        model = GPT2LMHeadModel.from_pretrained("gpt2", config=config)
    else:
        print("\n[Model] Initializing GPT-2 Small randomly using original GPT-2 initialization:")
        model = GPT2LMHeadModel(config)
    print(f"  - Hidden Dimension: {config.n_embd}")
    print(f"  - Layers: {config.n_layer}")
    print(f"  - Attention Heads: {config.n_head}")
    print(f"  - Head Dimension: {config.n_embd // config.n_head}")
    print(f"  - Sliding Window Size (W): {config.sliding_window}")
    print(f"  - Context Window (n_positions): {config.n_positions}")

    model.to(device)
    model.train()

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] Total parameters: {total_params:,} (Trainable: {trainable_params:,})")

    # 3. Setup Optimizer & LR Scheduler
    optimizer = create_optimizer(model, weight_decay=weight_decay, learning_rate=learning_rate)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, max_steps)

    start_step = 0
    start_epoch = 0
    best_val_loss = float("inf")
    metrics_log_path = "./training_logs/train_metrics.json"
    metrics_log = []
    if os.path.exists(metrics_log_path) and resume_checkpoint:
        try:
            with open(metrics_log_path, "r", encoding="utf-8") as f:
                metrics_log = json.load(f)
        except Exception:
            metrics_log = []

    # 4. Resume if requested
    if resume_checkpoint and os.path.exists(resume_checkpoint):
        print(f"[Resume] Loading checkpoint from {resume_checkpoint}...")
        checkpoint = torch.load(resume_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if checkpoint.get("scheduler_state_dict") and scheduler:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_step = checkpoint.get("step", 0)
        start_epoch = checkpoint.get("epoch", 0)
        best_val_loss = checkpoint.get("best_val_loss", float("inf"))
        print(f"[Resume] Resumed from step {start_step}, epoch {start_epoch}, best_val_loss: {best_val_loss:.4f}")
        init_val_loss, init_val_ppl = evaluate(model, val_loader, device, max_eval_batches=20)
        print(f"[Resume Baseline] Initial Val Loss: {init_val_loss:.4f} (PPL: {init_val_ppl:.2f})")
        sys.stdout.flush()

    # 5. Training Loop
    print("\n[Training] Commencing next-token prediction training on FULL Tiny WebText dataset...")
    sys.stdout.flush()
    global_step = start_step
    epoch = start_epoch
    t_start = time.time()
    accumulated_loss = 0.0

    while global_step < max_steps:
        epoch += 1
        for batch_idx, batch in enumerate(train_loader):
            if global_step >= max_steps:
                break

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            # Mixed precision context if requested
            use_amp = mixed_precision and (device.type == "cpu" or device.type == "cuda")
            if device.type == "cuda":
                amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            else:
                amp_dtype = torch.bfloat16

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss / gradient_accumulation_steps

            loss.backward()
            accumulated_loss += loss.item() * gradient_accumulation_steps

            if (batch_idx + 1) % gradient_accumulation_steps == 0:
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                step_loss = accumulated_loss / gradient_accumulation_steps
                accumulated_loss = 0.0
                current_lr = scheduler.get_last_lr()[0]

                # Periodic Evaluation
                if global_step % eval_interval == 0 or global_step == 1:
                    val_loss, perplexity = evaluate(model, val_loader, device, max_eval_batches=20)
                    elapsed = time.time() - t_start
                    train_ppl = math.exp(min(step_loss, 20.0))
                    print(
                        f"Step {global_step:5d}/{max_steps} | "
                        f"Train Loss: {step_loss:.4f} (PPL: {train_ppl:6.2f}) | "
                        f"Val Loss: {val_loss:.4f} (PPL: {perplexity:6.2f}) | "
                        f"LR: {current_lr:.2e} | "
                        f"Elapsed: {elapsed:.1f}s"
                    )
                    sys.stdout.flush()

                    metrics_log.append({
                        "step": global_step,
                        "epoch": epoch,
                        "train_loss": step_loss,
                        "val_loss": val_loss,
                        "perplexity": perplexity,
                        "learning_rate": current_lr,
                        "elapsed_seconds": elapsed,
                    })
                    os.makedirs("./training_logs", exist_ok=True)
                    with open(metrics_log_path, "w", encoding="utf-8") as f:
                        json.dump(metrics_log, f, indent=2)

                    # Save best checkpoint
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        best_ckpt_path = os.path.join(checkpoint_dir, "best_checkpoint.pt")
                        save_checkpoint(best_ckpt_path, model, optimizer, scheduler, global_step, epoch, best_val_loss, config)

                elif global_step % 100 == 0:
                    print(f"Step {global_step:5d}/{max_steps} | Train Loss: {step_loss:.4f} | LR: {current_lr:.2e}")
                    sys.stdout.flush()

                # Periodic checkpointing
                if global_step % save_interval == 0:
                    ckpt_path = os.path.join(checkpoint_dir, f"checkpoint_step_{global_step}.pt")
                    save_checkpoint(ckpt_path, model, optimizer, scheduler, global_step, epoch, best_val_loss, config)

    # 6. Save final model and tokenizer (bfloat16, sharded <85MB for GitHub compatibility)
    print("\n[Save] Saving final model, configuration, and tokenizer...")
    sys.stdout.flush()
    os.makedirs(final_model_dir, exist_ok=True)
    model.to(torch.bfloat16).save_pretrained(final_model_dir, safe_serialization=True, max_shard_size="85MB")
    tokenizer.save_pretrained(final_model_dir)

    # Save metrics log
    os.makedirs("./training_logs", exist_ok=True)
    with open("./training_logs/train_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_log, f, indent=2)

    # Also save latest checkpoint
    latest_ckpt_path = os.path.join(checkpoint_dir, "latest_checkpoint.pt")
    save_checkpoint(latest_ckpt_path, model, optimizer, scheduler, global_step, epoch, best_val_loss, config)

    print(f"[Done] Training on FULL dataset successfully completed!")
    print(f"[Done] Final model saved to: {final_model_dir}")
    print(f"[Done] Training metrics saved to: ./training_logs/train_metrics.json")
    print(f"[Done] Best validation loss achieved: {best_val_loss:.4f}")
    sys.stdout.flush()
    return model, config, tokenizer, metrics_log


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train GPT-2 Small with Causal Sliding Window Attention.")
    parser.add_argument("--n_layer", type=int, default=12, help="Number of transformer layers")
    parser.add_argument("--n_head", type=int, default=12, help="Number of attention heads")
    parser.add_argument("--n_embd", type=int, default=768, help="Embedding hidden dimension")
    parser.add_argument("--n_positions", type=int, default=2048, help="Maximum positional embedding context length")
    parser.add_argument("--sliding_window", type=int, default=256, help="Sliding window size W")
    parser.add_argument("--block_size", type=int, default=512, help="Sequence block length")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size per forward pass")
    parser.add_argument("--grad_accum", type=int, default=2, help="Gradient accumulation steps")
    parser.add_argument("--learning_rate", type=float, default=5e-4, help="Peak learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.05, help="AdamW weight decay for regularization")
    parser.add_argument("--max_steps", type=int, default=2000, help="Maximum training steps")
    parser.add_argument("--eval_interval", type=int, default=100, help="Validation interval")
    parser.add_argument("--save_interval", type=int, default=250, help="Checkpoint interval")
    parser.add_argument("--mixed_precision", action="store_true", default=True, help="Enable bfloat16 mixed precision")
    parser.add_argument("--device", type=str, default="cuda", help="Device to train on (cuda or cpu)")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--use_cache_only", action="store_true", default=False, help="Use cached file dataset instead of full streaming")
    parser.add_argument("--pretrained", action="store_true", default=False, help="Initialize from pretrained GPT-2 weights before training with SWA")
    args = parser.parse_args()

    train(
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        n_positions=args.n_positions,
        sliding_window=args.sliding_window,
        block_size=args.block_size,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        max_steps=args.max_steps,
        eval_interval=args.eval_interval,
        save_interval=args.save_interval,
        mixed_precision=args.mixed_precision,
        full_dataset=not args.use_cache_only,
        pretrained=args.pretrained,
        resume_checkpoint=args.resume,
        device_name=args.device,
    )
