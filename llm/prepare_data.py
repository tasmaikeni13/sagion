"""Reproducible FineWeb-Edu (sample-10BT) Llama-2 32k BPE data preparation.

Downloads parquet shards into RAM-backed /dev/shm (deleting each parquet file immediately
after tokenization), packs tokens as uint16 ([BOS] + doc_tokens + [EOS]), and creates
strictly non-overlapping:
  - val:      held-out validation set from 013_00000.parquet (16,777,217 tokens, ~33.5 MB)
  - train_1b: 1B-token training split from 000_00000..001_00000.parquet (1,050,000,000 tokens, 8 shards)
  - train_3b: 3B-token training split from 002_00000..006_00000.parquet (3,050,000,000 tokens, 8 shards)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from llm.cluster import REPO_ROOT, check_worker_disk, sync_path_to_workers

DATA_DIR = REPO_ROOT / "data"
TOKENIZER_DIR = DATA_DIR / "tokenizer"
SHM_TMP_DIR = Path("/dev/shm/tmp_fineweb_edu")

TOKENIZER_REPO = "NousResearch/Llama-2-7b-hf"
DATASET_REPO = "HuggingFaceFW/fineweb-edu"

BOS_ID = 1
EOS_ID = 2
VOCAB_SIZE = 32000

SPLIT_SOURCES = {
    "val": ["sample/10BT/013_00000.parquet"],
    "1b": ["sample/10BT/000_00000.parquet", "sample/10BT/001_00000.parquet"],
    "3b": [
        "sample/10BT/002_00000.parquet",
        "sample/10BT/003_00000.parquet",
        "sample/10BT/004_00000.parquet",
        "sample/10BT/005_00000.parquet",
        "sample/10BT/006_00000.parquet",
    ],
}

# Exact token targets (all multiples of 8 for clean 8-worker sharding; val has +1 for causal shift)
SPLIT_TARGETS = {
    "val": 16_777_217,       # 8192 sequences of 2048 tokens (+1) -> ~33.5 MB
    "1b": 1_050_000_000,     # 8 x 131,250,000 tokens (~2.10 GB total, covers 4005 steps @ 262k tok/step)
    "3b": 3_050_000_000,     # 8 x 381,250,000 tokens (~6.10 GB total, covers 11634 steps @ 262k tok/step)
}

_WORKER_TOKENIZER: Tokenizer | None = None


def _init_worker_tokenizer(tok_path: str) -> None:
    global _WORKER_TOKENIZER
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    _WORKER_TOKENIZER = Tokenizer.from_file(tok_path)


def _encode_chunk(texts: list[str]) -> np.ndarray:
    assert _WORKER_TOKENIZER is not None
    encs = _WORKER_TOKENIZER.encode_batch(texts, add_special_tokens=False)
    total = sum(len(e.ids) + 2 for e in encs)
    out = np.empty(total, dtype=np.uint16)
    pos = 0
    for e in encs:
        ids = e.ids
        n = len(ids)
        out[pos] = BOS_ID
        if n > 0:
            out[pos + 1 : pos + 1 + n] = ids
        out[pos + 1 + n] = EOS_ID
        pos += n + 2
    return out


def ensure_tokenizer() -> Path:
    TOKENIZER_DIR.mkdir(parents=True, exist_ok=True)
    tok_json = TOKENIZER_DIR / "tokenizer.json"
    tok_cfg = TOKENIZER_DIR / "tokenizer_config.json"
    if not tok_json.exists():
        hf_hub_download(TOKENIZER_REPO, "tokenizer.json", local_dir=str(TOKENIZER_DIR))
    if not tok_cfg.exists():
        hf_hub_download(TOKENIZER_REPO, "tokenizer_config.json", local_dir=str(TOKENIZER_DIR))
    tok = Tokenizer.from_file(str(tok_json))
    assert tok.get_vocab_size() == VOCAB_SIZE, f"Expected vocab 32000, got {tok.get_vocab_size()}"
    assert tok.token_to_id("<s>") == BOS_ID and tok.token_to_id("</s>") == EOS_ID
    return tok_json


def _tokenize_parquet_stream(
    parquet_files: list[str],
    target_tokens: int,
    tok_path: Path,
    num_workers: int,
    batch_rows: int = 256,
    row_group_batch: int = 16,
) -> np.ndarray:
    """Stream parquet files one at a time via /dev/shm and return exact-length uint16 array."""
    SHM_TMP_DIR.mkdir(parents=True, exist_ok=True)
    buf = np.empty(target_tokens, dtype=np.uint16)
    written = 0
    docs_seen = 0
    t0 = time.perf_counter()

    with ProcessPoolExecutor(
        max_workers=num_workers,
        initializer=_init_worker_tokenizer,
        initargs=(str(tok_path),),
    ) as pool:
        for rel_path in parquet_files:
            if written >= target_tokens:
                break
            dl_dir = SHM_TMP_DIR / "dl"
            cache_dir = SHM_TMP_DIR / "hf_cache"
            dl_dir.mkdir(parents=True, exist_ok=True)
            cache_dir.mkdir(parents=True, exist_ok=True)
            print(f"[prepare_data] Downloading {rel_path} into /dev/shm...", flush=True)
            local_pq = hf_hub_download(
                DATASET_REPO,
                rel_path,
                repo_type="dataset",
                local_dir=str(dl_dir),
                cache_dir=str(cache_dir),
            )
            try:
                pf = pq.ParquetFile(local_pq)
                for rg_start in range(0, pf.num_row_groups, row_group_batch):
                    if written >= target_tokens:
                        break
                    rg_ids = list(range(rg_start, min(rg_start + row_group_batch, pf.num_row_groups)))
                    table = pf.read_row_groups(rg_ids, columns=["text"])
                    texts = table.column("text").to_pylist()
                    docs_seen += len(texts)
                    chunks = [texts[i : i + batch_rows] for i in range(0, len(texts), batch_rows)]
                    for arr in pool.map(_encode_chunk, chunks):
                        need = target_tokens - written
                        if need <= 0:
                            break
                        take = min(need, arr.size)
                        buf[written : written + take] = arr[:take]
                        written += take
                    elapsed = time.perf_counter() - t0
                    print(
                        f"  {rel_path} rg={rg_ids[-1] + 1}/{pf.num_row_groups}: "
                        f"{written:,}/{target_tokens:,} tokens ({written / 1e6 / max(elapsed, 1e-3):.2f} Mtok/s)",
                        flush=True,
                    )
            finally:
                # Immediately delete downloaded parquet & HF cache inside /dev/shm
                shutil.rmtree(dl_dir, ignore_errors=True)
                shutil.rmtree(cache_dir, ignore_errors=True)

    if written < target_tokens:
        raise RuntimeError(f"Insufficient tokens in {parquet_files}: got {written:,} < {target_tokens:,}")
    return buf


def build_split(split_name: str, tok_path: Path, num_workers: int, sync_workers: bool) -> dict[str, object]:
    target = SPLIT_TARGETS[split_name]
    sources = SPLIT_SOURCES[split_name]
    print(f"\n=== Building split '{split_name}' (target={target:,} tokens from {sources}) ===", flush=True)
    tokens = _tokenize_parquet_stream(sources, target, tok_path, num_workers=num_workers)

    if split_name == "val":
        out_path = DATA_DIR / "val.bin"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tokens.tofile(out_path)
        meta = {
            "split": "val",
            "total_tokens": int(tokens.size),
            "vocab_size": VOCAB_SIZE,
            "bos_id": BOS_ID,
            "eos_id": EOS_ID,
            "sources": sources,
            "dtype": "uint16",
            "bytes": int(out_path.stat().st_size),
        }
        with open(DATA_DIR / "val_meta.json", "w") as f:
            json.dump(meta, f, indent=2)
        if sync_workers:
            print("[prepare_data] Syncing val.bin + tokenizer to all 8 workers...", flush=True)
            sync_path_to_workers(TOKENIZER_DIR)
            sync_path_to_workers(out_path)
            sync_path_to_workers(DATA_DIR / "val_meta.json")
        return meta

    split_dir = DATA_DIR / f"train_{split_name}"
    split_dir.mkdir(parents=True, exist_ok=True)
    assert target % 8 == 0
    shard_len = target // 8
    shard_files = []
    for i in range(8):
        shard_path = split_dir / f"shard_{i:02d}.bin"
        tokens[i * shard_len : (i + 1) * shard_len].tofile(shard_path)
        shard_files.append(str(shard_path.name))

    meta = {
        "split": f"train_{split_name}",
        "total_tokens": int(target),
        "num_shards": 8,
        "tokens_per_shard": int(shard_len),
        "vocab_size": VOCAB_SIZE,
        "bos_id": BOS_ID,
        "eos_id": EOS_ID,
        "sources": sources,
        "dtype": "uint16",
        "shard_files": shard_files,
        "bytes_total": int(target * 2),
    }
    with open(split_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    if sync_workers:
        print(f"[prepare_data] Syncing {split_dir.name} ({target * 2 / 1e9:.2f} GB) to all 8 workers...", flush=True)
        sync_path_to_workers(split_dir)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="+", default=["val", "1b"], choices=["val", "1b", "3b"])
    parser.add_argument("--num-workers", type=int, default=64)
    parser.add_argument("--no-sync", action="store_true")
    args = parser.parse_args()

    os.environ["HF_HUB_CACHE"] = str(SHM_TMP_DIR / "hf_cache")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("[prepare_data] Checking disk headroom across all 8 workers...", flush=True)
    disk = check_worker_disk(min_free_gb=15.0)
    print("[prepare_data] Worker free GB:", {k: v["avail_gb"] for k, v in disk.items()}, flush=True)

    tok_path = ensure_tokenizer()
    if not args.no_sync:
        sync_path_to_workers(TOKENIZER_DIR)

    try:
        summaries = {}
        for sp in args.splits:
            summaries[sp] = build_split(sp, tok_path, num_workers=args.num_workers, sync_workers=not args.no_sync)
        print("\n=== Data Preparation Complete ===")
        print(json.dumps(summaries, indent=2))
    finally:
        shutil.rmtree(SHM_TMP_DIR, ignore_errors=True)


if __name__ == "__main__":
    main()
