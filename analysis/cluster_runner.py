"""Cluster distribution utilities for the 8-worker (32-chip) TPU v4-64 pod."""

from __future__ import annotations

import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Sequence

REPO_ROOT = Path("/home/tasma/sagion")
ANALYSIS_DIR = REPO_ROOT / "analysis"
RESULTS_DIR = ANALYSIS_DIR / "results"
PLOTS_DIR = ANALYSIS_DIR / "plots"

WORKERS = [
    {"name": "w-0", "ip": "10.130.0.32", "is_local": True},
    {"name": "w-1", "ip": "10.130.0.26", "is_local": False},
    {"name": "w-2", "ip": "10.130.0.29", "is_local": False},
    {"name": "w-3", "ip": "10.130.0.27", "is_local": False},
    {"name": "w-4", "ip": "10.130.0.28", "is_local": False},
    {"name": "w-5", "ip": "10.130.0.30", "is_local": False},
    {"name": "w-6", "ip": "10.130.0.33", "is_local": False},
    {"name": "w-7", "ip": "10.130.0.31", "is_local": False},
]

SSH_KEY = "/home/tasma/.ssh/google_compute_engine"
VENV_ACTIVATE = "/home/tasma/.venv_sagion/bin/activate"


def _ssh_cmd(ip: str, remote_cmd: str) -> list[str]:
    return [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "ConnectTimeout=10",
        "-i",
        SSH_KEY,
        ip,
        remote_cmd,
    ]


def run_on_worker(worker: dict[str, Any], cmd: str, timeout: int = 3600) -> subprocess.CompletedProcess[str]:
    if worker["is_local"]:
        return subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=timeout)
    return subprocess.run(_ssh_cmd(worker["ip"], cmd), capture_output=True, text=True, timeout=timeout)


def sync_analysis_to_workers() -> None:
    """Rsync/tar analysis/ python files (excluding large results) to all remote workers in parallel."""
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    tar_path = "/tmp/sagion_analysis_sync.tar.gz"
    subprocess.run(
        [
            "tar",
            "-czf",
            tar_path,
            "-C",
            str(REPO_ROOT),
            "--exclude=analysis/results/*",
            "--exclude=analysis/plots/*",
            "--exclude=**/__pycache__",
            "analysis",
        ],
        check=True,
    )

    def _push(w: dict[str, Any]) -> str:
        if w["is_local"]:
            return f"{w['name']}: local"
        ip = w["ip"]
        subprocess.run(
            [
                "scp",
                "-q",
                "-o",
                "BatchMode=yes",
                "-o",
                "StrictHostKeyChecking=no",
                "-i",
                SSH_KEY,
                tar_path,
                f"{ip}:{tar_path}",
            ],
            check=True,
        )
        res = run_on_worker(
            w,
            f"mkdir -p /home/tasma/sagion/analysis/results /home/tasma/sagion/analysis/plots && "
            f"tar -xzf {tar_path} -C /home/tasma/sagion",
        )
        if res.returncode != 0:
            raise RuntimeError(f"Sync failed on {w['name']}: {res.stderr}")
        return f"{w['name']}: synced"

    with ThreadPoolExecutor(max_workers=len(WORKERS)) as ex:
        futs = [ex.submit(_push, w) for w in WORKERS]
        for f in as_completed(futs):
            f.result()


def fetch_remote_file(worker: dict[str, Any], remote_path: str, local_path: str) -> None:
    if worker["is_local"]:
        return
    subprocess.run(
        [
            "scp",
            "-q",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=no",
            "-i",
            SSH_KEY,
            f"{worker['ip']}:{remote_path}",
            local_path,
        ],
        check=True,
    )


def run_32chip_shards(
    script_relpath: str,
    shard_configs: Sequence[dict[str, Any]],
    job_tag: str,
    chips_per_slot: int = 1,
    timeout: int = 3600,
    skip_existing: bool = False,
) -> list[dict[str, Any]]:
    """
    Distribute shard_configs across all 8 workers using independent TPU chip slots.
    With chips_per_slot=1, runs up to 32 concurrent TPU tasks across the pod.
    With chips_per_slot=4, runs up to 8 concurrent 4-chip TPU/CPU tasks across the pod.
    """
    sync_analysis_to_workers()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    slots: list[tuple[dict[str, Any], str, str]] = []
    if chips_per_slot == 1:
        for w in WORKERS:
            for c in range(4):
                slots.append((w, str(c), "1,1,1"))
    elif chips_per_slot == 4:
        for w in WORKERS:
            slots.append((w, "0,1,2,3", "2,2,1"))
    else:
        raise ValueError("chips_per_slot must be 1 or 4")

    # Write shard payload files locally and push them via scp or inline base64
    results: list[dict[str, Any]] = [{} for _ in shard_configs]

    # Load cached shards first, then distribute remaining shards across all 32 slots cleanly
    pending_indices: list[int] = []
    for idx in range(len(shard_configs)):
        remote_out = f"/home/tasma/sagion/analysis/results/{job_tag}_shard_{idx:04d}.json"
        if skip_existing and os.path.exists(remote_out):
            with open(remote_out, "r") as f:
                results[idx] = json.load(f)
        else:
            pending_indices.append(idx)

    if not pending_indices:
        return results

    def _run_slot(slot_idx: int, task_indices: list[int]) -> None:
        worker, vis_devs, chip_bounds = slots[slot_idx]
        for idx in task_indices:
            remote_out = f"/home/tasma/sagion/analysis/results/{job_tag}_shard_{idx:04d}.json"
            cfg = shard_configs[idx]
            cfg_json = json.dumps(cfg)
            remote_cfg = f"/tmp/{job_tag}_cfg_{idx:04d}.json"
            # Write config on worker
            cmd = (
                f"cat <<'EOF' > {remote_cfg}\n{cfg_json}\nEOF\n"
                f"source {VENV_ACTIVATE} && "
                f"cd /home/tasma/sagion && "
                f"PYTHONPATH=/home/tasma/sagion "
                f"OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 "
                f"TPU_CHIPS_PER_PROCESS_BOUNDS={chip_bounds} "
                f"TPU_PROCESS_BOUNDS=1,1,1 "
                f"TPU_VISIBLE_DEVICES={vis_devs} "
                f"python3 {script_relpath} --config {remote_cfg} --output {remote_out}"
            )
            res = run_on_worker(worker, cmd, timeout=timeout)
            if res.returncode != 0:
                raise RuntimeError(
                    f"Shard {idx} failed on {worker['name']} (dev={vis_devs}):\n"
                    f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
                )
            fetch_remote_file(worker, remote_out, remote_out)
            with open(remote_out, "r") as f:
                results[idx] = json.load(f)

    # Round-robin assign pending shards across all slots
    slot_assignments: list[list[int]] = [[] for _ in slots]
    for pos, idx in enumerate(pending_indices):
        slot_assignments[pos % len(slots)].append(idx)

    active = [(s, t) for s, t in enumerate(slot_assignments) if t]
    with ThreadPoolExecutor(max_workers=len(active)) as ex:
        futs = [ex.submit(_run_slot, s, t) for s, t in active]
        for f in as_completed(futs):
            f.result()

    return results
