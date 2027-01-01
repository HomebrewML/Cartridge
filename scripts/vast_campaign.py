#!/usr/bin/env python3
"""Turnkey Vast.ai multi-GPU launcher, syncer, and safe teardown for Cartridge."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from cartridge.hpo import PRISMBO_INSTALL_SPEC

ROOT = Path(__file__).resolve().parent.parent
VASTAI_BIN = Path.home() / ".local" / "bin" / "vastai"
DEFAULT_IMAGE = "vastai/pytorch:cuda-13.2.1-auto"


def _load_api_key(env_file: Path) -> str:
    val = os.environ.get("VAST_AI_API_KEY", "").strip()
    if val:
        return val
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            if k.strip() == "VAST_AI_API_KEY":
                return v.strip().strip('"').strip("'")
    raise RuntimeError(f"VAST_AI_API_KEY not found in environment or {env_file}")


def _vast_bin() -> str:
    if VASTAI_BIN.is_file():
        return str(VASTAI_BIN)
    found = shutil.which("vastai")
    if found:
        return found
    raise FileNotFoundError(f"vastai CLI not found in {VASTAI_BIN} or PATH")


def _run_vast(args: list[str], api_key: str, *, parse_json: bool = True, timeout_s: int = 120) -> Any:
    with tempfile.TemporaryDirectory(prefix="vast_cfg_") as tdir:
        cfg_dir = Path(tdir) / ".config" / "vastai"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        key_file = cfg_dir / "vast_api_key"
        key_file.write_text(api_key, encoding="utf-8")
        os.chmod(key_file, 0o600)
        env = os.environ.copy()
        env.setdefault("PYTHONUSERBASE", str(Path.home() / ".local"))
        env["HOME"] = tdir
        cmd = [_vast_bin(), "--raw", *args] if parse_json else [_vast_bin(), *args]
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            env=env,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"vastai {' '.join(args[:2])} failed (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}")
        if not parse_json:
            return proc.stdout
        raw = proc.stdout.strip()
        return json.loads(raw) if raw else {}


def _min_cuda_from_image(image: str) -> str | None:
    m = re.search(r"cuda[-_]?(\d+\.\d+)", image)
    return m.group(1) if m else None


def _search_offers(
    api_key: str,
    *,
    gpu_name: str,
    num_gpus: int,
    max_hourly_usd: float,
    min_cpu_cores: int,
    min_ram_gb: int,
    min_disk_gb: int,
    min_reliability: float,
    min_cuda: str | None = None,
) -> list[dict[str, Any]]:
    gpu_q = gpu_name.replace(" ", "_")
    cuda_clause = f" cuda_vers>={min_cuda}" if min_cuda else ""
    query = (
        f"rentable=true verified=true num_gpus={num_gpus} gpu_name={gpu_q} "
        f"dph<={max_hourly_usd} cpu_cores_effective>={min_cpu_cores} "
        f"cpu_ram>={min_ram_gb} disk_space>={min_disk_gb} "
        f"reliability>={min_reliability} inet_down>=1000{cuda_clause}"
    )
    offers = _run_vast(["search", "offers", "-o", "dph", query], api_key, parse_json=True)
    if not isinstance(offers, list):
        return []
    return sorted(offers, key=lambda o: float(o.get("dph_total", 1e9)))


def _ssh_opts(ssh_port: int) -> list[str]:
    return [
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "ConnectTimeout=15",
        "-o", "ServerAliveInterval=30",
        "-o", "ServerAliveCountMax=6",
        "-p", str(ssh_port),
    ]


def _wait_for_ssh(api_key: str, instance_id: int, timeout_s: int = 420) -> tuple[str, int]:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        info = _run_vast(["show", "instance", str(instance_id)], api_key, parse_json=True)
        status = str(info.get("actual_status", ""))
        host = info.get("ssh_host")
        port = info.get("ssh_port")
        if status == "running" and host and port:
            probe = subprocess.run(
                ["ssh", *_ssh_opts(int(port)), f"root@{host}", "echo READY"],
                capture_output=True,
                text=True,
                check=False,
            )
            if probe.returncode == 0 and "READY" in probe.stdout:
                return str(host), int(port)
        time.sleep(8)
    raise TimeoutError(f"Instance {instance_id} did not become SSH-ready within {timeout_s}s")


def _bootstrap_remote(host: str, port: int, *, image: str = DEFAULT_IMAGE) -> None:
    subprocess.run(["ssh", *_ssh_opts(port), f"root@{host}", "mkdir -p /workspace/cartridge"], check=True)
    rsync_cmd = [
        "rsync", "-az", "--delete",
        "--exclude", ".env",
        "--exclude", ".git",
        "--exclude", "results",
        "--exclude", "dist",
        "--exclude", "build",
        "--exclude", "*.egg-info",
        "--exclude", "__pycache__",
        "--exclude", "*.so",
        "-e", f"ssh {' '.join(_ssh_opts(port))}",
        f"{ROOT}/",
        f"root@{host}:/workspace/cartridge/",
    ]
    subprocess.run(rsync_cmd, check=True)

    cuda_ver = _min_cuda_from_image(image)
    torch_upgrade = (
        f"pip install --quiet --upgrade torch --index-url https://download.pytorch.org/whl/cu{cuda_ver.replace('.', '')} || true\n"
        if cuda_ver
        else ""
    )
    setup_script = (
        "set -euo pipefail\n"
        'export PATH="/venv/main/bin:/opt/conda/bin:/usr/local/cuda/bin:$PATH"\n'
        "cd /workspace/cartridge\n"
        "pip install --quiet --upgrade pip 'setuptools>=77' 'packaging>=24.2' wheel\n"
        f"{torch_upgrade}"
        "pip install --quiet scipy scikit-learn optuna matplotlib pillow pytest ruff gymnasium\n"
        "pip install --quiet --no-deps heavyball\n"
        f"pip install --quiet --no-deps '{PRISMBO_INSTALL_SPEC}'\n"
        "CARTRIDGE_NATIVE=1 pip install --no-build-isolation --no-deps -e .\n"
        "python3 -c 'import torch; print(\"PyTorch:\", torch.__version__, \"CUDA:\", torch.version.cuda)'\n"
        "python3 -c 'from lightbench.hpo import PrismBO; print(\"PrismBO OK:\", PrismBO)'\n"
        "cartridge doctor\n"
        "cartridge bench --env-sizes 64,256,1024\n"
    )
    subprocess.run(["ssh", *_ssh_opts(port), f"root@{host}", "bash -s"], input=setup_script, text=True, check=True)


def _cmd_offers(args: argparse.Namespace) -> int:
    api_key = _load_api_key(ROOT / ".env")
    offers = _search_offers(
        api_key,
        gpu_name=args.gpu,
        num_gpus=args.num_gpus,
        max_hourly_usd=args.max_hourly_usd,
        min_cpu_cores=args.min_cpu_cores,
        min_ram_gb=args.min_ram_gb,
        min_disk_gb=args.min_disk_gb,
        min_reliability=args.min_reliability,
        min_cuda=_min_cuda_from_image(args.image),
    )
    if not offers:
        print("No matching Vast.ai offers found.")
        return 1
    print(f"| {'Offer ID':>9s} | {'GPU':18s} | {'N':>2s} | {'$/hr':>7s} | {'CPUs':>5s} | {'RAM(GB)':>7s} | {'Rel%':>6s} | {'Location':14s} |")
    print("|---:|---|---:|---:|---:|---:|---:|---|")
    for o in offers[: args.limit]:
        print(
            f"| {int(o['id']):9d} | {str(o.get('gpu_name', '?'))[:18]:18s} | {int(o.get('num_gpus', 0)):2d} | "
            f"${float(o.get('dph_total', 0.0)):6.3f} | {float(o.get('cpu_cores_effective', 0.0)):5.1f} | "
            f"{float(o.get('cpu_ram', 0.0))/1024.0:7.1f} | {100.0*float(o.get('reliability', 0.0)):5.1f}% | "
            f"{str(o.get('geolocation', '?'))[:14]:14s} |"
        )
    return 0


def _cmd_launch(args: argparse.Namespace) -> int:
    api_key = _load_api_key(ROOT / ".env")
    offers = _search_offers(
        api_key,
        gpu_name=args.gpu,
        num_gpus=args.num_gpus,
        max_hourly_usd=args.max_hourly_usd,
        min_cpu_cores=args.min_cpu_cores,
        min_ram_gb=args.min_ram_gb,
        min_disk_gb=args.min_disk_gb,
        min_reliability=args.min_reliability,
        min_cuda=_min_cuda_from_image(args.image),
    )
    if not offers:
        raise RuntimeError("No matching Vast.ai offers found under current constraints.")
    if args.offer_id:
        matches = [o for o in offers if int(o["id"]) == int(args.offer_id)]
        best = matches[0] if matches else offers[0]
    else:
        best = offers[0]
    dph = float(best["dph_total"])
    plan = {
        "offer_id": int(best["id"]),
        "gpu_name": best.get("gpu_name"),
        "num_gpus": int(best.get("num_gpus", args.num_gpus)),
        "dph_total": round(dph, 4),
        "state_dir": args.state_dir,
    }
    print(json.dumps(plan, indent=2))
    if not args.confirm:
        print("\n[DRY-RUN] Preview only. Re-run with --confirm to create the instance.")
        return 0

    state_dir = Path(args.state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    resp = _run_vast(
        [
            "create", "instance", str(int(best["id"])),
            "--image", args.image,
            "--disk", str(args.disk_gb),
            "--ssh", "--direct",
            "--label", "cartridge",
        ],
        api_key,
        parse_json=True,
    )
    inst_id = int(resp["new_contract"])
    meta_path = state_dir / ".vast_instance.json"
    meta_path.write_text(
        json.dumps({"instance_id": inst_id, "offer": plan, "created_at": time.time()}, indent=2),
        encoding="utf-8",
    )
    print(f"[vast] Created instance {inst_id} (${dph:.3f}/hr); waiting for SSH...", flush=True)
    host, port = _wait_for_ssh(api_key, inst_id)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.update({"ssh_host": host, "ssh_port": port})
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    _bootstrap_remote(host, port, image=args.image)
    print(f"[vast] Ready on {host}:{port} (state saved in {meta_path})", flush=True)
    return 0


def _cmd_sync(args: argparse.Namespace) -> int:
    state_dir = Path(args.state_dir)
    meta = json.loads((state_dir / ".vast_instance.json").read_text(encoding="utf-8"))
    host, port = str(meta["ssh_host"]), int(meta["ssh_port"])
    remote_path = args.remote_dir or f"/workspace/cartridge/{state_dir.as_posix().lstrip('./')}/"
    subprocess.run(
        [
            "rsync", "-az",
            "-e", f"ssh {' '.join(_ssh_opts(port))}",
            f"root@{host}:{remote_path}",
            f"{state_dir}/",
        ],
        check=True,
    )
    print(f"[sync] Synced {remote_path} -> {state_dir}", flush=True)
    return 0


def _cmd_destroy(args: argparse.Namespace) -> int:
    api_key = _load_api_key(ROOT / ".env")
    state_dir = Path(args.state_dir)
    meta = json.loads((state_dir / ".vast_instance.json").read_text(encoding="utf-8"))
    inst_id = int(meta["instance_id"])
    _run_vast(["destroy", "instance", "-y", str(inst_id)], api_key, parse_json=False)
    print(f"[vast] Destroyed tracked Cartridge instance {inst_id}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Vast.ai multi-GPU utility for Cartridge")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_off = sub.add_parser("offers", help="List matching Vast.ai GPU offers")
    p_off.add_argument("--gpu", default="RTX 4090")
    p_off.add_argument("--num-gpus", type=int, default=8)
    p_off.add_argument("--max-hourly-usd", type=float, default=4.5)
    p_off.add_argument("--min-cpu-cores", type=int, default=32)
    p_off.add_argument("--min-ram-gb", type=int, default=64)
    p_off.add_argument("--min-disk-gb", type=int, default=80)
    p_off.add_argument("--min-reliability", type=float, default=0.97)
    p_off.add_argument("--image", default=DEFAULT_IMAGE)
    p_off.add_argument("--limit", type=int, default=10)

    p_run = sub.add_parser("launch", help="Create and bootstrap a Vast.ai GPU node with PrismBO + Cartridge C11")
    p_run.add_argument("--state-dir", default="results/campaign")
    p_run.add_argument("--gpu", default="RTX 4090")
    p_run.add_argument("--num-gpus", type=int, default=8)
    p_run.add_argument("--max-hourly-usd", type=float, default=4.5)
    p_run.add_argument("--min-cpu-cores", type=int, default=32)
    p_run.add_argument("--min-ram-gb", type=int, default=64)
    p_run.add_argument("--min-disk-gb", type=int, default=100)
    p_run.add_argument("--disk-gb", type=int, default=100)
    p_run.add_argument("--min-reliability", type=float, default=0.97)
    p_run.add_argument("--offer-id", type=int, default=0, help="Optional specific offer ID from `offers`")
    p_run.add_argument("--image", default=DEFAULT_IMAGE)
    p_run.add_argument("--confirm", action="store_true")

    p_sync = sub.add_parser("sync", help="Rsync remote results back locally")
    p_sync.add_argument("--state-dir", required=True)
    p_sync.add_argument("--remote-dir", default=None)

    p_dst = sub.add_parser("destroy", help="Destroy ONLY the instance tracked in --state-dir")
    p_dst.add_argument("--state-dir", required=True)

    args = ap.parse_args()
    return {"offers": _cmd_offers, "launch": _cmd_launch, "sync": _cmd_sync, "destroy": _cmd_destroy}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
