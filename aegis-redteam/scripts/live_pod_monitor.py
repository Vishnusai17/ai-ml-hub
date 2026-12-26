"""Zero-overhead live pod telemetry monitor for CPU, cgroup RAM, GPU VRAM/Util, and Disk."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _read_int(path: Path) -> Optional[int]:
    try:
        raw = path.read_text(encoding="utf-8").strip()
        return int(raw) if raw.isdigit() else None
    except OSError:
        return None


def read_pod_ram_gib() -> Tuple[float, Optional[float]]:
    """Read cgroup memory usage & limit (v2 then v1), falling back to /proc/meminfo."""
    used_b = _read_int(Path("/sys/fs/cgroup/memory.current")) or _read_int(
        Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")
    )
    max_raw = None
    for p in (Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")):
        if p.exists():
            max_raw = p.read_text(encoding="utf-8").strip()
            break
    used_gib = (used_b / (1024 ** 3)) if used_b is not None else 0.0
    if max_raw and max_raw != "max" and max_raw.isdigit() and int(max_raw) < 10 ** 15:
        return used_gib, int(max_raw) / (1024 ** 3)
    return used_gib, None


def read_cpu_times() -> Optional[Tuple[int, int]]:
    """Return (total_jiffies, idle_jiffies) from /proc/stat."""
    stat = Path("/proc/stat")
    if not stat.exists():
        return None
    first = stat.read_text(encoding="utf-8").splitlines()[0].split()
    if first[0] != "cpu":
        return None
    vals = [int(x) for x in first[1:]]
    idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
    return sum(vals), idle


def read_gpu_stats() -> Dict[str, float]:
    """Query nvidia-smi without importing torch or allocating CUDA memory."""
    if not shutil.which("nvidia-smi"):
        return {"gpu_util": 0.0, "vram_used_gib": 0.0, "vram_total_gib": 0.0, "temp_c": 0.0}
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3.0,
        ).strip()
        line = out.splitlines()[0]
        util, used_mb, total_mb, temp = [float(x.strip()) for x in line.split(",")]
        return {
            "gpu_util": util,
            "vram_used_gib": used_mb / 1024.0,
            "vram_total_gib": total_mb / 1024.0,
            "temp_c": temp,
        }
    except Exception:
        return {"gpu_util": 0.0, "vram_used_gib": 0.0, "vram_total_gib": 0.0, "temp_c": 0.0}


def sample_once(prev_cpu: Optional[Tuple[int, int]]) -> Tuple[Dict[str, Any], Optional[Tuple[int, int]]]:
    cur_cpu = read_cpu_times()
    cpu_pct = 0.0
    if prev_cpu and cur_cpu:
        dt = cur_cpu[0] - prev_cpu[0]
        di = cur_cpu[1] - prev_cpu[1]
        if dt > 0:
            cpu_pct = 100.0 * (dt - di) / dt
    ram_used, ram_lim = read_pod_ram_gib()
    gpu = read_gpu_stats()
    home_free = shutil.disk_usage(Path.home()).free / (1024 ** 3)
    tmp_free = shutil.disk_usage(Path("/tmp")).free / (1024 ** 3) if Path("/tmp").exists() else 0.0
    return {
        "t": time.time(),
        "cpu_pct": round(cpu_pct, 1),
        "ram_used_gib": round(ram_used, 2),
        "ram_limit_gib": round(ram_lim, 2) if ram_lim else None,
        **{k: round(v, 2) for k, v in gpu.items()},
        "home_free_gib": round(home_free, 2),
        "tmp_free_gib": round(tmp_free, 1),
    }, cur_cpu


def _bar(pct: float, width: int = 20) -> str:
    pct_c = max(0.0, min(100.0, pct))
    filled = int(round((pct_c / 100.0) * width))
    return "#" * filled + "-" * (width - filled)


def plot_trace(samples: List[Dict[str, Any]], out_png: Path) -> None:
    import matplotlib.pyplot as plt

    if not samples:
        return
    t0 = samples[0]["t"]
    xs = [s["t"] - t0 for s in samples]
    fig, axes = plt.subplots(3, 1, figsize=(8, 6.5), sharex=True)

    axes[0].plot(xs, [s["ram_used_gib"] for s in samples], label="Pod RAM Used (GiB)", color="tab:blue")
    if samples[0]["ram_limit_gib"]:
        axes[0].axhline(samples[0]["ram_limit_gib"], ls="--", color="tab:red", label="Pod RAM Limit")
    axes[0].set_ylabel("GiB")
    axes[0].legend(loc="upper left")
    axes[0].set_title("Live Pod Telemetry (RAM, GPU VRAM/Util, CPU)")

    axes[1].plot(xs, [s["vram_used_gib"] for s in samples], label="VRAM Used (GiB)", color="tab:green")
    axes[1].plot(xs, [s["gpu_util"] / 100.0 * max(1.0, s["vram_total_gib"]) for s in samples],
                 ls=":", color="tab:orange", label="GPU Util (scaled)")
    axes[1].set_ylabel("VRAM (GiB)")
    axes[1].legend(loc="upper left")

    axes[2].plot(xs, [s["cpu_pct"] for s in samples], label="CPU %", color="tab:purple")
    axes[2].set_ylabel("CPU %")
    axes[2].set_xlabel("Seconds elapsed")
    axes[2].set_ylim(0, 105)
    axes[2].legend(loc="upper left")

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=140)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Live zero-VRAM-overhead pod resource monitor")
    parser.add_argument("--interval", type=float, default=2.0)
    parser.add_argument("--samples", type=int, default=30, help="0 for infinite until Ctrl-C")
    parser.add_argument("--out-dir", default="/tmp/aegis_telemetry")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "telemetry.jsonl"
    png_path = out_dir / "pod_telemetry.png"

    prev_cpu = read_cpu_times()
    collected: List[Dict[str, Any]] = []
    idx = 0
    try:
        while args.samples == 0 or idx < args.samples:
            time.sleep(args.interval)
            snap, prev_cpu = sample_once(prev_cpu)
            collected.append(snap)
            with jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(snap) + "\n")

            ram_lim = snap["ram_limit_gib"] or 16.0
            ram_pct = 100.0 * snap["ram_used_gib"] / ram_lim
            vram_tot = snap["vram_total_gib"] or 40.0
            vram_pct = 100.0 * snap["vram_used_gib"] / vram_tot
            print(
                f"[{idx + 1:03d}] RAM [{_bar(ram_pct)}] {snap['ram_used_gib']:.2f}/{ram_lim:.1f}G | "
                f"VRAM [{_bar(vram_pct)}] {snap['vram_used_gib']:.1f}/{vram_tot:.1f}G (GPU {snap['gpu_util']:.0f}%) | "
                f"CPU [{_bar(snap['cpu_pct'])}] {snap['cpu_pct']:.1f}% | /tmp free {snap['tmp_free_gib']}G"
            )
            idx += 1
    except KeyboardInterrupt:
        pass

    try:
        plot_trace(collected, png_path)
        print(f"Saved live telemetry plot -> {png_path} and log -> {jsonl_path}")
    except ImportError:
        print(f"Saved telemetry log -> {jsonl_path} (install matplotlib to render PNG)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
