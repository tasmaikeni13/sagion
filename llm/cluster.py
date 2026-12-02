"""Multi-host cluster orchestration and storage-aware utilities for 8-worker (32-chip) TPU v4-64."""

from __future__ import annotations

import os
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/home/tasma/sagion")
VENV_PYTHON = "/home/tasma/.venv_sagion/bin/python"
SSH_KEY = "/home/tasma/.ssh/google_compute_engine"

WORKERS: list[dict[str, Any]] = [
    {"id": 0, "name": "w-0", "ip": "10.130.0.32", "is_local": True},
    {"id": 1, "name": "w-1", "ip": "10.130.0.26", "is_local": False},
    {"id": 2, "name": "w-2", "ip": "10.130.0.29", "is_local": False},
    {"id": 3, "name": "w-3", "ip": "10.130.0.27", "is_local": False},
    {"id": 4, "name": "w-4", "ip": "10.130.0.28", "is_local": False},
    {"id": 5, "name": "w-5", "ip": "10.130.0.30", "is_local": False},
    {"id": 6, "name": "w-6", "ip": "10.130.0.33", "is_local": False},
    {"id": 7, "name": "w-7", "ip": "10.130.0.31", "is_local": False},
]


def _ssh_opts() -> list[str]:
    return [
        "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=no",
        "-o", "ConnectTimeout=15",
        "-i", SSH_KEY,
    ]


def run_on_worker(worker: dict[str, Any], cmd: str, timeout: int = 3600) -> subprocess.CompletedProcess[str]:
    if worker["is_local"]:
        return subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=timeout)
    return subprocess.run(["ssh", *_ssh_opts(), worker["ip"], cmd], capture_output=True, text=True, timeout=timeout)


def run_on_all_workers(cmd: str, timeout: int = 3600) -> list[tuple[dict[str, Any], subprocess.CompletedProcess[str]]]:
    with ThreadPoolExecutor(max_workers=len(WORKERS)) as ex:
        futs = {ex.submit(run_on_worker, w, cmd, timeout): w for w in WORKERS}
        results = []
        for f in as_completed(futs):
            results.append((futs[f], f.result()))
    results.sort(key=lambda x: x[0]["id"])
    return results


def sync_code_to_workers() -> None:
    """Sync analysis/ and llm/ source code (excluding results/plots/caches) to all workers."""
    tar_path = "/tmp/sagion_llm_code.tar.gz"
    subprocess.run(
        [
            "tar", "-czf", tar_path, "-C", str(REPO_ROOT),
            "--exclude=analysis/results/*",
            "--exclude=analysis/plots/*",
            "--exclude=llm/results/*",
            "--exclude=llm/plots/*",
            "--exclude=**/__pycache__",
            "analysis", "llm",
        ],
        check=True,
    )

    def _push(w: dict[str, Any]) -> None:
        if w["is_local"]:
            return
        ip = w["ip"]
        subprocess.run(["scp", "-q", *_ssh_opts(), tar_path, f"{ip}:{tar_path}"], check=True)
        res = run_on_worker(w, f"mkdir -p {REPO_ROOT} && tar -xzf {tar_path} -C {REPO_ROOT}")
        if res.returncode != 0:
            raise RuntimeError(f"Code sync failed on {w['name']}: {res.stderr}")

    with ThreadPoolExecutor(max_workers=len(WORKERS)) as ex:
        for f in [ex.submit(_push, w) for w in WORKERS]:
            f.result()


def sync_path_to_workers(local_path: Path | str, remote_path: Path | str | None = None) -> None:
    """Sync a file or directory from w-0 to all remote workers in parallel."""
    local_path = Path(local_path)
    remote_path = Path(remote_path) if remote_path is not None else local_path
    if local_path.is_dir():
        tar_path = f"/tmp/sync_{local_path.name}_{os.getpid()}.tar.gz"
        subprocess.run(["tar", "-cf", tar_path, "-C", str(local_path.parent), local_path.name], check=True)
        try:
            def _push_dir(w: dict[str, Any]) -> None:
                if w["is_local"]:
                    return
                ip = w["ip"]
                subprocess.run(["scp", "-q", *_ssh_opts(), tar_path, f"{ip}:{tar_path}"], check=True)
                res = run_on_worker(
                    w,
                    f"mkdir -p {remote_path.parent} && tar -xf {tar_path} -C {remote_path.parent} && rm -f {tar_path}",
                )
                if res.returncode != 0:
                    raise RuntimeError(f"Dir sync failed on {w['name']}: {res.stderr}")

            with ThreadPoolExecutor(max_workers=len(WORKERS)) as ex:
                for f in [ex.submit(_push_dir, w) for w in WORKERS]:
                    f.result()
        finally:
            if os.path.exists(tar_path):
                os.remove(tar_path)
    else:
        def _push_file(w: dict[str, Any]) -> None:
            if w["is_local"]:
                return
            res = run_on_worker(w, f"mkdir -p {remote_path.parent}")
            if res.returncode != 0:
                raise RuntimeError(res.stderr)
            subprocess.run(["scp", "-q", *_ssh_opts(), str(local_path), f"{w['ip']}:{remote_path}"], check=True)

        with ThreadPoolExecutor(max_workers=len(WORKERS)) as ex:
            for f in [ex.submit(_push_file, w) for w in WORKERS]:
                f.result()


def check_worker_disk(min_free_gb: float = 10.0) -> dict[str, dict[str, float]]:
    """Check free space on `/` across all 8 workers and raise if any falls below min_free_gb."""
    res_list = run_on_all_workers("df -BG --output=avail,used,size / | tail -n 1")
    report: dict[str, dict[str, float]] = {}
    low: list[str] = []
    for w, r in res_list:
        if r.returncode != 0:
            raise RuntimeError(f"df failed on {w['name']}: {r.stderr}")
        parts = r.stdout.strip().split()
        avail = float(parts[0].rstrip("G"))
        used = float(parts[1].rstrip("G"))
        size = float(parts[2].rstrip("G"))
        report[w["name"]] = {"avail_gb": avail, "used_gb": used, "size_gb": size}
        if avail < min_free_gb:
            low.append(f"{w['name']}={avail:.1f}GB")
    if low:
        raise RuntimeError(f"Storage safety trigger: low disk on {', '.join(low)} (< {min_free_gb} GB)")
    return report


def cleanup_checkpoints_everywhere(ckpt_root: str = "/home/tasma/sagion/checkpoints") -> None:
    """Delete checkpoints across all 8 workers to prevent storage exhaustion."""
    res_list = run_on_all_workers(f"rm -rf {ckpt_root}/*")
    for w, r in res_list:
        if r.returncode != 0:
            raise RuntimeError(f"Checkpoint cleanup failed on {w['name']}: {r.stderr}")


def fetch_dir_from_any_worker(remote_dir: Path | str, local_dir: Path | str, sentinel_file: str) -> str | None:
    """Find which remote worker wrote sentinel_file (e.g. pid==0) and copy directory back to w-0."""
    remote_dir = Path(remote_dir)
    local_dir = Path(local_dir)
    if (local_dir / sentinel_file).exists():
        return "w-0"
    for w in WORKERS:
        if w["is_local"]:
            continue
        r = run_on_worker(w, f"test -f {remote_dir / sentinel_file}")
        if r.returncode == 0:
            local_dir.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["scp", "-q", "-r", *_ssh_opts(), f"{w['ip']}:{remote_dir}", str(local_dir.parent)],
                check=True,
            )
            return w["name"]
    return None


def launch_32tpu_job(
    module_name: str,
    cli_args: list[str],
    log_dir: Path,
    timeout: int = 14400,
    stream_all_workers: bool = True,
) -> dict[str, Any]:
    """
    Launch a JAX multi-host job across all 8 workers (32 TPU v4 chips) simultaneously.
    Streams live stdout lines from all workers (so pid==0 prints in real time regardless of host)
    and saves per-worker logs.
    """
    sync_code_to_workers()
    log_dir.mkdir(parents=True, exist_ok=True)
    run_all_cmd = (
        f"mkdir -p {log_dir} && "
        f"cd {REPO_ROOT} && "
        f"PYTHONPATH={REPO_ROOT} "
        f"{VENV_PYTHON} -u -m {module_name} {' '.join(cli_args)}"
    )
    print_lock = threading.Lock()

    def _run_w(w: dict[str, Any]) -> tuple[str, int, str, str]:
        cmd = ["bash", "-lc", run_all_cmd] if w["is_local"] else ["ssh", *_ssh_opts(), w["ip"], run_all_cmd]
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        lines: list[str] = []
        log_file = log_dir / f"{w['name']}.log"
        with open(log_file, "w") as lf:
            assert proc.stdout is not None
            for line in proc.stdout:
                lf.write(line)
                lf.flush()
                lines.append(line)
                if stream_all_workers:
                    with print_lock:
                        print(f"[{w['name']}] {line}", end="", flush=True)
        rc = proc.wait(timeout=timeout)
        return w["name"], rc, "".join(lines), ""

    out: dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=len(WORKERS)) as ex:
        futs = [ex.submit(_run_w, w) for w in WORKERS]
        for f in as_completed(futs):
            name, rc, stdout, stderr = f.result()
            out[name] = {"rc": rc, "stdout": stdout, "stderr": stderr}

    failed = [k for k, v in out.items() if v["rc"] != 0]
    if failed:
        err_msgs = "\n\n".join(
            f"=== {k} (rc={out[k]['rc']}) ===\nOUTPUT tail:\n{out[k]['stdout'][-2000:]}"
            for k in sorted(failed)
        )
        raise RuntimeError(f"32-TPU job failed on workers {failed}:\n{err_msgs}")
    return out
