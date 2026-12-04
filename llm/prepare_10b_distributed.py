"""Distributed 8-worker (1,920-vCPU) parallel FineWeb-Edu 10B tokenization with 1-shard-per-worker storage.

Each of the 8 TPU workers downloads and tokenizes a strictly disjoint slice of `sample/10BT/000..012`
into `/dev/shm` (RAM-backed, deleted immediately after each parquet), keeping ONLY its local
`shard_local.bin` (~2.525 GB = 1.2625B uint16 tokens) on disk.
Total corpus across 8 workers = 10.10B tokens; zero overlap with `val.bin` (`013_00000.parquet`).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, hf_hub_download
from tokenizers import Tokenizer

from llm.cluster import (
    REPO_ROOT,
    VENV_PYTHON,
    WORKERS,
    check_worker_disk,
    run_on_all_workers,
    run_on_worker,
    sync_code_to_workers,
    sync_path_to_workers,
)
from llm.prepare_data import BOS_ID, DATASET_REPO, EOS_ID, TOKENIZER_DIR, VOCAB_SIZE, ensure_tokenizer

DATA_DIR = REPO_ROOT / "data"
SPLIT_10B_DIR = DATA_DIR / "train_10b"
TARGET_TOKENS_PER_WORKER = 1_262_500_000  # 8 * 1.2625B = 10.10B tokens (~2.525 GB per worker)

_TOK: Tokenizer | None = None


def _init_tok(tok_path: str) -> None:
    global _TOK
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    _TOK = Tokenizer.from_file(tok_path)


def _encode_batch(texts: list[str]) -> np.ndarray:
    assert _TOK is not None
    encs = _TOK.encode_batch(texts, add_special_tokens=False)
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


def run_worker_slice(worker_id: int, slice_spec_json: str, target_tokens: int, num_proc: int) -> None:
    spec: list[list[Any]] = json.loads(slice_spec_json)
    tok_path = TOKENIZER_DIR / "tokenizer.json"
    if not tok_path.exists():
        raise FileNotFoundError(f"Missing tokenizer on worker {worker_id}: {tok_path}")

    shm_dir = Path(f"/dev/shm/tmp_10b_w{worker_id}")
    shutil.rmtree(shm_dir, ignore_errors=True)
    shm_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HUB_CACHE"] = str(shm_dir / "hf_cache")

    buf = np.empty(target_tokens, dtype=np.uint16)
    written = 0
    docs_seen = 0
    used_sources: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    try:
        with ProcessPoolExecutor(max_workers=num_proc, initializer=_init_tok, initargs=(str(tok_path),)) as pool:
            for rel_path, rg_start, rg_end in spec:
                if written >= target_tokens:
                    break
                dl_dir = shm_dir / "dl"
                cache_dir = shm_dir / "hf_cache"
                dl_dir.mkdir(parents=True, exist_ok=True)
                cache_dir.mkdir(parents=True, exist_ok=True)
                print(f"[w-{worker_id}] Downloading {rel_path} (rgs {rg_start}..{rg_end-1}) into /dev/shm...", flush=True)
                local_pq = hf_hub_download(
                    DATASET_REPO,
                    rel_path,
                    repo_type="dataset",
                    local_dir=str(dl_dir),
                    cache_dir=str(cache_dir),
                )
                try:
                    pf = pq.ParquetFile(local_pq)
                    rgs_done_start = rg_start
                    rgs_done_end = rg_start
                    for b_start in range(rg_start, rg_end, 16):
                        if written >= target_tokens:
                            break
                        rg_ids = list(range(b_start, min(b_start + 16, rg_end)))
                        table = pf.read_row_groups(rg_ids, columns=["text"])
                        texts = table.column("text").to_pylist()
                        docs_seen += len(texts)
                        chunks = [texts[i : i + 256] for i in range(0, len(texts), 256)]
                        for arr in pool.map(_encode_batch, chunks):
                            need = target_tokens - written
                            if need <= 0:
                                break
                            take = min(need, arr.size)
                            buf[written : written + take] = arr[:take]
                            written += take
                        rgs_done_end = rg_ids[-1] + 1
                    used_sources.append({
                        "file": rel_path,
                        "rg_assigned": [rg_start, rg_end],
                        "rg_consumed": [rgs_done_start, rgs_done_end],
                    })
                    elapsed = time.perf_counter() - t0
                    print(
                        f"[w-{worker_id}] {rel_path} done: {written:,}/{target_tokens:,} tok "
                        f"({written / 1e6 / max(elapsed, 1e-3):.2f} Mtok/s)",
                        flush=True,
                    )
                finally:
                    shutil.rmtree(dl_dir, ignore_errors=True)
                    shutil.rmtree(cache_dir, ignore_errors=True)
    finally:
        shutil.rmtree(shm_dir, ignore_errors=True)

    if written < target_tokens:
        raise RuntimeError(f"[w-{worker_id}] Insufficient tokens: {written:,} < {target_tokens:,}")

    SPLIT_10B_DIR.mkdir(parents=True, exist_ok=True)
    out_bin = SPLIT_10B_DIR / "shard_local.bin"
    tmp_bin = SPLIT_10B_DIR / "shard_local.tmp.bin"
    buf.tofile(tmp_bin)
    os.replace(tmp_bin, out_bin)

    meta_local = {
        "worker_id": worker_id,
        "host": os.uname().nodename,
        "tokens": int(target_tokens),
        "bytes": int(out_bin.stat().st_size),
        "docs_seen": int(docs_seen),
        "wall_sec": float(time.perf_counter() - t0),
        "sources": used_sources,
    }
    with open(SPLIT_10B_DIR / "meta_local.json", "w") as f:
        json.dump(meta_local, f, indent=2)
    print(f"[w-{worker_id}] Wrote {out_bin} ({out_bin.stat().st_size / 1e9:.3f} GB) in {meta_local['wall_sec']:.1f}s", flush=True)


def _plan_worker_slices(n_workers: int = 8) -> list[list[list[Any]]]:
    """Partition all row groups of sample/10BT/000..012 evenly across 8 workers without overlap."""
    fs = HfFileSystem()
    file_rgs: list[tuple[str, int]] = []
    for i in range(13):
        rel = f"sample/10BT/{i:03d}_00000.parquet"
        with fs.open(f"datasets/{DATASET_REPO}/{rel}", "rb") as f:
            pf = pq.ParquetFile(f)
            file_rgs.append((rel, int(pf.num_row_groups)))

    total_rgs = sum(r for _, r in file_rgs)
    # Build flat range boundaries and slice into 8 disjoint contiguous segments
    slices: list[list[list[Any]]] = [[] for _ in range(n_workers)]
    boundaries = [(k * total_rgs) // n_workers for k in range(n_workers + 1)]

    for wid in range(n_workers):
        g_start, g_end = boundaries[wid], boundaries[wid + 1]
        cur = 0
        for rel, n_rg in file_rgs:
            f_start, f_end = cur, cur + n_rg
            cur = f_end
            ov_s = max(g_start, f_start)
            ov_e = min(g_end, f_end)
            if ov_s < ov_e:
                slices[wid].append([rel, ov_s - f_start, ov_e - f_start])
    return slices


def orchestrate_10b(target_per_worker: int = TARGET_TOKENS_PER_WORKER, num_proc_per_worker: int = 128) -> dict[str, Any]:
    meta_path = SPLIT_10B_DIR / "meta.json"
    if meta_path.exists():
        # Verify all 8 workers have shard_local.bin of expected size
        exp_bytes = target_per_worker * 2
        checks = run_on_all_workers(f"stat -c %s {SPLIT_10B_DIR / 'shard_local.bin'} 2>/dev/null || echo 0")
        if all(r.stdout.strip() == str(exp_bytes) for _, r in checks):
            print("[prepare_10b] Verified distributed train_10b already present on all 8 workers.", flush=True)
            with open(meta_path, "r") as f:
                return json.load(f)

    t0 = time.perf_counter()
    print("[prepare_10b] Checking disk headroom on all 8 workers...", flush=True)
    pre_disk = check_worker_disk(min_free_gb=20.0)
    print("[prepare_10b] Pre-prep free GB:", {k: v["avail_gb"] for k, v in pre_disk.items()}, flush=True)

    ensure_tokenizer()
    sync_path_to_workers(TOKENIZER_DIR)
    sync_code_to_workers()

    print("[prepare_10b] Planning disjoint row-group slices across sample/10BT/000..012...", flush=True)
    slices = _plan_worker_slices(len(WORKERS))
    for wid, sl in enumerate(slices):
        print(f"  w-{wid}: {sl}", flush=True)

    def _run_w(w: dict[str, Any]) -> dict[str, Any]:
        wid = w["id"]
        spec_json = json.dumps(slices[wid])
        cmd = (
            f"cd {REPO_ROOT} && PYTHONPATH={REPO_ROOT} "
            f"{VENV_PYTHON} -u -m llm.prepare_10b_distributed "
            f"--worker-slice --worker-id {wid} --target-tokens {target_per_worker} "
            f"--num-proc {num_proc_per_worker} --slice-json '{spec_json}'"
        )
        res = run_on_worker(w, cmd, timeout=3600)
        if res.returncode != 0:
            raise RuntimeError(f"10B worker prep failed on {w['name']}:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
        print(res.stdout, end="", flush=True)
        r_meta = run_on_worker(w, f"cat {SPLIT_10B_DIR / 'meta_local.json'}")
        return json.loads(r_meta.stdout)

    worker_metas: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=len(WORKERS)) as ex:
        futs = [ex.submit(_run_w, w) for w in WORKERS]
        for f in futs:
            worker_metas.append(f.result())
    worker_metas.sort(key=lambda m: m["worker_id"])

    # Verify exact shard sizes across all 8 workers
    exp_bytes = target_per_worker * 2
    checks = run_on_all_workers(f"stat -c %s {SPLIT_10B_DIR / 'shard_local.bin'}")
    for w, r in checks:
        got = int(r.stdout.strip())
        if got != exp_bytes:
            raise RuntimeError(f"Size mismatch on {w['name']}: got {got}, expected {exp_bytes}")

    post_disk = check_worker_disk(min_free_gb=20.0)
    print("[prepare_10b] Post-prep free GB:", {k: v["avail_gb"] for k, v in post_disk.items()}, flush=True)

    meta = {
        "split": "train_10b",
        "layout": "distributed_shard_local",
        "total_tokens": int(target_per_worker * len(WORKERS)),
        "tokens_per_worker": int(target_per_worker),
        "bytes_per_worker": int(exp_bytes),
        "bytes_total_cluster": int(exp_bytes * len(WORKERS)),
        "vocab_size": VOCAB_SIZE,
        "bos_id": BOS_ID,
        "eos_id": EOS_ID,
        "dtype": "uint16",
        "sources_disjoint_from_val": [f"sample/10BT/{i:03d}_00000.parquet" for i in range(13)],
        "wall_sec": float(time.perf_counter() - t0),
        "workers": worker_metas,
        "post_disk_free_gb": {k: v["avail_gb"] for k, v in post_disk.items()},
    }
    SPLIT_10B_DIR.mkdir(parents=True, exist_ok=True)
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    sync_path_to_workers(meta_path)
    print(f"\n=== DISTRIBUTED 10B DATA PREP COMPLETE in {meta['wall_sec']:.1f}s ===", flush=True)
    return meta


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--worker-slice", action="store_true")
    p.add_argument("--worker-id", type=int, default=0)
    p.add_argument("--target-tokens", type=int, default=TARGET_TOKENS_PER_WORKER)
    p.add_argument("--num-proc", type=int, default=128)
    p.add_argument("--slice-json", type=str, default="[]")
    args = p.parse_args()

    if args.worker_slice:
        run_worker_slice(args.worker_id, args.slice_json, args.target_tokens, args.num_proc)
    else:
        orchestrate_10b(target_per_worker=args.target_tokens, num_proc_per_worker=args.num_proc)


if __name__ == "__main__":
    main()
