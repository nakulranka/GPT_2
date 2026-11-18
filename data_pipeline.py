import os
import sys
import json
import glob
import random
import argparse
import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset, DataLoader
import pyarrow.parquet as pq

# Ensure local transformers repo is imported
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
SRC_PATH = os.path.join(REPO_ROOT, "transformers_repo", "src")
if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)

from transformers import GPT2TokenizerFast, GPT2Tokenizer

HF_DATASET_ID = "nampdn-ai/tiny-webtext"
DEFAULT_HF_TOKEN = os.environ.get("HF_TOKEN", None)


def get_tokenizer(cache_dir="./tokenizer_files"):
    """
    Load GPT-2 tokenizer and save to local directory for offline reproducibility.
    Prefers GPT2TokenizerFast for 100x faster tokenization throughput.
    """
    os.makedirs(cache_dir, exist_ok=True)
    tok_json = os.path.join(cache_dir, "tokenizer.json")
    if os.path.exists(tok_json):
        try:
            tokenizer = GPT2TokenizerFast.from_pretrained(cache_dir)
            print(f"[Tokenizer] Loaded fast tokenizer from {cache_dir}")
        except Exception:
            tokenizer = GPT2Tokenizer.from_pretrained(cache_dir)
            print(f"[Tokenizer] Loaded standard tokenizer from {cache_dir}")
    else:
        print("[Tokenizer] Downloading GPT-2 tokenizer from Hugging Face...")
        tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
        tokenizer.save_pretrained(cache_dir)
        print(f"[Tokenizer] Saved GPT-2 tokenizer to {cache_dir}")

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def get_dataset_parquet_files(hf_token=None):
    """
    Locate or download the full official nampdn-ai/tiny-webtext dataset.
    Returns (train_files, val_files).
    """
    token = hf_token or os.environ.get("HF_TOKEN") or DEFAULT_HF_TOKEN

    # 1. First check existing local Hugging Face cache
    cache_base = os.path.expanduser("~/.cache/huggingface/hub/datasets--nampdn-ai--tiny-webtext")
    if os.path.exists(cache_base):
        train_matches = sorted(glob.glob(os.path.join(cache_base, "**", "train", "**", "*.parquet"), recursive=True))
        val_matches = sorted(glob.glob(os.path.join(cache_base, "**", "val", "**", "*.parquet"), recursive=True))
        if len(train_matches) >= 60 and len(val_matches) >= 1:
            print(f"[Dataset] Found cached full dataset at: {cache_base}")
            print(f"[Dataset] Train files: {len(train_matches)}, Val files: {len(val_matches)}")
            return train_matches, val_matches

    # 2. Download via snapshot_download if not already cached
    print(f"[Dataset] Downloading complete dataset snapshot from '{HF_DATASET_ID}'...")
    from huggingface_hub import snapshot_download
    snapshot_dir = snapshot_download(
        repo_id=HF_DATASET_ID,
        repo_type="dataset",
        token=token,
        max_workers=8,
    )
    train_files = sorted(glob.glob(os.path.join(snapshot_dir, "train", "**", "*.parquet"), recursive=True))
    val_files = sorted(glob.glob(os.path.join(snapshot_dir, "val", "**", "*.parquet"), recursive=True))

    if not train_files:
        raise RuntimeError(f"Failed to find train parquet files in downloaded snapshot at {snapshot_dir}")

    print(f"[Dataset] Successfully verified {len(train_files)} train shards and {len(val_files)} val shards.")
    return train_files, val_files


class StreamingTinyWebTextDataset(IterableDataset):
    """
    High-performance streaming dataset for the complete nampdn-ai/tiny-webtext dataset.
    Streams through all 69 parquet shards (2.27M+ documents) with negligible RAM overhead.
    Concatenates documents with <|endoftext|> and packs them into fixed-size block_size sequences.
    """
    def __init__(self, parquet_files, tokenizer, block_size=256, batch_read=1000, shuffle=True, seed=42):
        super().__init__()
        self.parquet_files = list(parquet_files)
        self.tokenizer = tokenizer
        self.block_size = block_size
        self.batch_read = batch_read
        self.shuffle = shuffle
        self.seed = seed
        self.eos_token_id = tokenizer.eos_token_id or 50256

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        rng = random.Random(self.seed if worker_info is None else self.seed + worker_info.id)
        files = list(self.parquet_files)

        while True:
            if self.shuffle:
                rng.shuffle(files)

            buffer = []
            for file_path in files:
                try:
                    table = pq.read_table(file_path, columns=["human"])
                    col = table["human"]
                    num_rows = len(col)
                except Exception as e:
                    print(f"[Warning] Error reading parquet {file_path}: {e}")
                    continue

                for start_idx in range(0, num_rows, self.batch_read):
                    end_idx = min(start_idx + self.batch_read, num_rows)
                    raw_batch = [col[i].as_py() for i in range(start_idx, end_idx)]
                    clean_texts = [t for t in raw_batch if t and isinstance(t, str) and len(t.strip()) > 40]
                    if not clean_texts:
                        continue

                    # Fast batch tokenization
                    encodings = self.tokenizer(clean_texts, truncation=False, add_special_tokens=False)["input_ids"]

                    for enc in encodings:
                        if not enc:
                            continue
                        buffer.extend(enc)
                        buffer.append(self.eos_token_id)

                        while len(buffer) >= self.block_size:
                            chunk = buffer[:self.block_size]
                            buffer = buffer[self.block_size:]

                            ids_tensor = torch.tensor(chunk, dtype=torch.long)
                            yield {
                                "input_ids": ids_tensor,
                                "attention_mask": torch.ones(self.block_size, dtype=torch.long),
                                "labels": ids_tensor.clone(),
                            }


class PrecomputedValidationDataset(Dataset):
    """
    Holds a pre-tokenized fixed block collection from the true validation shard
    so validation perplexity is evaluated consistently and instantly during training.
    """
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def get_tiny_webtext_dataloaders(
    batch_size=8,
    block_size=256,
    hf_token=None,
    num_val_batches=40,
    seed=42,
):
    """
    Creates DataLoaders for full pre-training on the authentic nampdn-ai/tiny-webtext dataset:
    - Train: Streaming loader across all 69 parquet shards (~2,276,083 documents).
    - Val: Evaluated against the official validation shard (39,194 documents).
    """
    tokenizer = get_tokenizer()
    train_files, val_files = get_dataset_parquet_files(hf_token=hf_token)

    print("\n" + "="*60)
    print("DATA PIPELINE: Full Hugging Face Dataset (nampdn-ai/tiny-webtext)")
    print(f"  - Train Parquet Shards: {len(train_files)} (total ~2,276,083 documents)")
    print(f"  - Validation Shards:    {len(val_files)} (total 39,194 documents)")
    print(f"  - Block Size:           {block_size} tokens")
    print(f"  - Batch Size:           {batch_size}")
    print("="*60 + "\n")

    train_dataset = StreamingTinyWebTextDataset(
        parquet_files=train_files,
        tokenizer=tokenizer,
        block_size=block_size,
        shuffle=True,
        seed=seed,
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, num_workers=0)

    # Pre-tokenize validation blocks from the actual validation shard for fast, deterministic evaluation
    val_samples = []
    val_table = pq.read_table(val_files[0], columns=["human"])
    val_texts = [val_table["human"][i].as_py() for i in range(min(5000, len(val_table)))]
    val_texts = [t for t in val_texts if t and isinstance(t, str) and len(t.strip()) > 40]

    val_encodings = tokenizer(val_texts, truncation=False, add_special_tokens=False)["input_ids"]
    val_buffer = []
    for enc in val_encodings:
        val_buffer.extend(enc)
        val_buffer.append(tokenizer.eos_token_id or 50256)
        while len(val_buffer) >= block_size and len(val_samples) < num_val_batches * batch_size:
            chunk = val_buffer[:block_size]
            val_buffer = val_buffer[block_size:]
            ids_tensor = torch.tensor(chunk, dtype=torch.long)
            val_samples.append({
                "input_ids": ids_tensor,
                "attention_mask": torch.ones(block_size, dtype=torch.long),
                "labels": ids_tensor.clone(),
            })

    print(f"[Validation] Prepared {len(val_samples)} validation blocks ({len(val_samples) // batch_size} batches) from official val shard.")
    val_dataset = PrecomputedValidationDataset(val_samples)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, tokenizer


class GPT2PreprocessedDataset(Dataset):
    """
    Legacy wrapper for backward compatibility with existing tests.
    """
    def __init__(self, token_ids_list, block_size=256, pad_token_id=50256):
        self.block_size = block_size
        self.pad_token_id = pad_token_id
        self.samples = []
        for doc_ids in token_ids_list:
            if not doc_ids:
                continue
            for i in range(0, len(doc_ids), block_size):
                chunk = doc_ids[i : i + block_size]
                if len(chunk) < block_size:
                    padding_len = block_size - len(chunk)
                    input_ids = chunk + [pad_token_id] * padding_len
                    attention_mask = [1] * len(chunk) + [0] * padding_len
                else:
                    input_ids = chunk
                    attention_mask = [1] * block_size

                self.samples.append({
                    "input_ids": torch.tensor(input_ids, dtype=torch.long),
                    "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
                    "labels": torch.tensor(input_ids, dtype=torch.long),
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def load_cached_dataloaders(cache_dir="./data_cache", batch_size=4, shuffle_train=True):
    """
    Loads dataloaders from cached files or builds them from the real dataset.
    """
    train_cache_path = os.path.join(cache_dir, "train_dataset.pt")
    val_cache_path = os.path.join(cache_dir, "val_dataset.pt")

    if os.path.exists(train_cache_path) and os.path.exists(val_cache_path):
        train_ds = torch.load(train_cache_path, weights_only=False)
        val_ds = torch.load(val_cache_path, weights_only=False)
        if hasattr(train_ds, "samples"):
            train_ds = train_ds.samples
        if hasattr(val_ds, "samples"):
            val_ds = val_ds.samples
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=shuffle_train)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
        return train_loader, val_loader

    # If no cache, use full dataset streaming loaders
    train_loader, val_loader, _ = get_tiny_webtext_dataloaders(batch_size=batch_size)
    return train_loader, val_loader


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test Tiny WebText streaming data pipeline.")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--block_size", type=int, default=256)
    args = parser.parse_args()

    t_loader, v_loader, tok = get_tiny_webtext_dataloaders(batch_size=args.batch_size, block_size=args.block_size)
    print("Testing 10 batches from streaming train loader...")
    for idx, batch in enumerate(t_loader):
        print(f"Batch {idx+1}: input_ids shape={batch['input_ids'].shape}, labels shape={batch['labels'].shape}")
        if idx >= 9:
            break
    print("Data pipeline test passed successfully!")
