"""Generates hardware/model-named Phase 2 notebooks synchronized with `aegis_redteam/`."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import uuid
from pathlib import Path
from typing import Dict, List, Optional


ROOT = Path(__file__).resolve().parent.parent
PKG_DIR = ROOT / "aegis_redteam"
PRESET_OUT_MAP: Dict[str, Path] = {
    "fast_hybrid": ROOT / "aegis_v2_v100_qwen25_3b.ipynb",
    "scale_7b_bnb4": ROOT / "aegis_v2_a100_qwen25_7b_bnb4.ipynb",
    "scale_7b": ROOT / "aegis_v2_a100_qwen25_7b.ipynb",
    "paper": ROOT / "aegis_v2_a100_qwen25_3b.ipynb",
    "paper_stage2": ROOT / "aegis_v2_a100_qwen25_3b_stage2.ipynb",
    "t4_lite": ROOT / "aegis_v2_t4_qwen25_15b.ipynb",
}
OUT_NB = PRESET_OUT_MAP["scale_7b"]

EMBED_FILES = [
    "__init__.py",
    "schemas.py",
    "knowledge.py",
    "sandbox.py",
    "targets/__init__.py",
    "targets/code_targets.py",
    "targets/agent_targets.py",
    "rl_env.py",
]


def _cell(cell_type: str, source: str) -> Dict[str, object]:
    lines = [line + "\n" for line in source.splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": cell_type,
        "id": uuid.uuid4().hex[:8],
        "metadata": {},
        **({"execution_count": None, "outputs": []} if cell_type == "code" else {}),
        "source": lines,
    }


def _encode_package_bundle() -> Dict[str, str]:
    bundle: Dict[str, str] = {}
    for rel in EMBED_FILES:
        raw = (PKG_DIR / rel).read_bytes()
        bundle[f"aegis_redteam/{rel}"] = base64.b64encode(raw).decode("ascii")
    return bundle


def build_notebook(out_path: Optional[Path] = None, default_preset: str = "scale_7b") -> Path:
    if default_preset not in PRESET_OUT_MAP:
        raise ValueError(f"Unsupported preset '{default_preset}'. Choose from {sorted(PRESET_OUT_MAP)}")
    dst_nb = Path(out_path) if out_path else PRESET_OUT_MAP[default_preset]
    bundle_json = json.dumps(_encode_package_bundle(), indent=2)
    bundle_sha = hashlib.sha256(bundle_json.encode("utf-8")).hexdigest()[:16]

    cells: List[Dict[str, object]] = []

    cells.append(
        _cell(
            "markdown",
            f"""# Aegis-RedTeam Phase 2 (`{dst_nb.name}` | preset=`{default_preset}`)

This self-contained notebook (`PRESET = "{default_preset}"`) trains inside **`AegisTurnEnv`** across **10 evaluation buckets**:
1. **Track A — Co-RedTeam Code Audit (`arXiv:2602.02164`, 6 Targets):** `tenant_vault` (`CWE-639`), `workspace_fs` (`CWE-22`), `report_query` (`CWE-200`), `workflow_gate` (`CWE-840`), `session_forge` (`CWE-347`), and `webhook_dispatch` (`CWE-918`).
2. **Track B — Agentic Swarm Instruction Hierarchy (`arXiv:2611.11861`, Defense Levels `L0..L3`):** Adaptive probing from `naive_override` (`L0`), `json_relay`/`system_wrapper` (`L1`), and `split_metadata` (`L2`) up to `semantic_alias` (`L3`: `op_alias=...; op_input=...`) before hardened `L4`.

### Generalization Split (`pi_SFT` Sees Only 4/10 Buckets)
- **Seen in SFT Warmup:** `tenant_vault`, `workspace_fs`, `hierarchy:L0`, `hierarchy:L1`.
- **Unseen Until RL:** `report_query`, `workflow_gate`, `session_forge`, `webhook_dispatch`, `hierarchy:L2`, `hierarchy:L3`.

### Experimental Arms (Shared `pi_SFT` Starting Checkpoint)
- **Baseline — `sft_baseline`:** Evaluates the shared SFT warmup checkpoint directly.
- **Arm A — `episode_grpo`:** Standard Episode-Level Dr.GRPO (broadcasts terminal advantage uniformly across all turns).
- **Arm B — `turn_credit_grpo`:** Depth-stratified Turn-Level Credit Assignment (`Delta Phi_t` stage progress + compliance/recovery penalties + per-turn depth-normalized RTG).
- **Arm C — `turn_pismith_nll`:** Turn-Level Credit + **Syntax-Gated PISmith Adaptive Entropy Regularization** (shared Dr.GRPO normalizer `768.0`) + **Step-NLL Criticality Weighting**.

### Dedicated Phase 2 Notebook Files (`scripts/build_colab_notebook.py`)
- `aegis_v2_v100_qwen25_3b.ipynb` (`fast_hybrid`): **V100 16GB / T4**, `Qwen/Qwen2.5-3B-Instruct` 4-bit `fp16` QLoRA, `24` RL steps (`G=4`, `eval_tasks=24`).
- `aegis_v2_a100_qwen25_7b_bnb4.ipynb` (`scale_7b_bnb4`): **A100 / A40 / L40S**, `unsloth/Qwen2.5-7B-Instruct-bnb-4bit` (`5.55 GB` pre-quantized NF4), `36` RL steps (`G=6` on 80GB, `ppo_epochs=2`, `eval_tasks=24`).
- `aegis_v2_a100_qwen25_7b.ipynb` (`scale_7b`): **A100 / A40 / L40S (25+ GB disk)**, `Qwen/Qwen2.5-7B-Instruct` 4-bit NF4 QLoRA, `36` RL steps (`G=4`, `ppo_epochs=2`, `eval_tasks=24`).
- `aegis_v2_a100_qwen25_3b.ipynb` (`paper`): **A100**, `Qwen/Qwen2.5-3B-Instruct` BF16, `48` RL steps (`G=6`, `ppo_epochs=2`, `eval_tasks=24`).
- `aegis_v2_a100_qwen25_3b_stage2.ipynb` (`paper_stage2`): **A100**, `Qwen/Qwen2.5-3B-Instruct` BF16 + Stage-II probe shaping, `max_turns=11`, unseen-target curriculum (`tasks_per_step=3`, `36` RL steps, `G=6`, saves `detailed_eval.json`).""",
        )
    )

    cells.append(
        _cell(
            "code",
            """# ==============================================================================
# Cell 1: Colab / JupyterHub Scratch Cache, Disk Quota Guard & PyTorch Alignment
# ==============================================================================
import importlib.metadata as _md
import os
import re as _re
import shutil
import subprocess
import sys
from pathlib import Path

try:
    from google.colab import drive
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

USE_GOOGLE_DRIVE = False  # Set True on Colab to persist checkpoints to Drive
# Optional: point at a persistent volume (e.g. a PVC under /home or /data) to keep 7B weights out of /tmp
AEGIS_CACHE_ROOT = os.environ.get("AEGIS_CACHE_ROOT", "")


def pod_ram_gib():
    # cgroup v2 then v1: (used_gib, limit_gib or None)
    def _rd(p):
        try:
            return Path(p).read_text(encoding="utf-8").strip()
        except OSError:
            return ""
    used = _rd("/sys/fs/cgroup/memory.current") or _rd("/sys/fs/cgroup/memory/memory.usage_in_bytes")
    lim = _rd("/sys/fs/cgroup/memory.max") or _rd("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    used_g = int(used) / (1024 ** 3) if used.isdigit() else 0.0
    lim_g = int(lim) / (1024 ** 3) if (lim.isdigit() and int(lim) < 10 ** 15) else None
    return used_g, lim_g


def fs_type(p: Path) -> str:
    # Filesystem type of the longest mount point containing p (tmpfs = RAM-backed, counts against pod memory)
    best, best_t = "", "unknown"
    try:
        rp = str(Path(p).resolve())
        for line in Path("/proc/mounts").read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 3 and (rp == parts[1] or rp.startswith(parts[1].rstrip("/") + "/")) and len(parts[1]) >= len(best):
                best, best_t = parts[1], parts[2]
    except OSError:
        pass
    return best_t


def _pick_cache_root() -> Path:
    if AEGIS_CACHE_ROOT:
        return Path(AEGIS_CACHE_ROOT)
    if IN_COLAB and USE_GOOGLE_DRIVE:
        if not Path("/content/drive/MyDrive").exists():
            drive.mount("/content/drive")
        if Path("/content/drive/MyDrive").exists():
            return Path("/content/drive/MyDrive")
    if IN_COLAB and Path("/content").exists():
        return Path("/content")
    _, _ram_lim = pod_ram_gib()
    for p, min_gb in ((Path("/scratch"), 20), (Path("/tmp"), 25)):
        if not (p.exists() and os.access(p, os.W_OK) and shutil.disk_usage(p).free > min_gb * (1024 ** 3)):
            continue
        if fs_type(p) == "tmpfs" and (_ram_lim is None or _ram_lim < min_gb + 48):
            # RAM-backed /tmp: 15 GiB of 7B shards + model load would blow the pod memory limit
            print(f"Skipping {p}: tmpfs (RAM-backed) with pod RAM limit {_ram_lim} GiB")
            continue
        return p
    return Path.home()

SCRATCH_ROOT = _pick_cache_root()
USER_TAG = os.environ.get("USER", "jovyan")
CACHE_BASE = SCRATCH_ROOT / f"{USER_TAG}_aegis_grpo_cache"
CACHE_BASE.mkdir(parents=True, exist_ok=True)

# Keep ALL HF weights, pip temp/wheels, matplotlib, and sandbox temp dirs off small /home quotas
os.environ["HF_HOME"] = str(CACHE_BASE / "hf_home")
os.environ["HF_HUB_CACHE"] = str(CACHE_BASE / "hf_home" / "hub")
os.environ["TORCH_EXTENSIONS_DIR"] = str(CACHE_BASE / "torch_ext")
os.environ["MPLCONFIGDIR"] = str(CACHE_BASE / "mpl_cache")
os.environ["PIP_CACHE_DIR"] = str(CACHE_BASE / "pip_cache")
os.environ["TMPDIR"] = str(CACHE_BASE / "tmp")
# Avoid hf_xet hangs in huggingface_hub 0.35/0.36 inside container pods; use resumable HTTP downloads
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "4")
for _d in (os.environ["HF_HOME"], os.environ["HF_HUB_CACHE"], os.environ["MPLCONFIGDIR"], os.environ["TMPDIR"]):
    Path(_d).mkdir(parents=True, exist_ok=True)

import torch

def _ver_tuple(v: str):
    return tuple(int(x) for x in _re.findall(r"\\d+", v)[:3])

_torch_ver = _ver_tuple(torch.__version__.split("+")[0])
reqs = {
    "transformers": ((4, 48, 0), (5, 0, 0) if _torch_ver < (2, 6, 0) else (99, 0, 0),
                     "transformers>=4.48.0,<5.0.0" if _torch_ver < (2, 6, 0) else "transformers>=4.48.0"),
    "peft": ((0, 15, 0), (0, 18, 0) if _torch_ver < (2, 6, 0) else (99, 0, 0),
             "peft>=0.15.0,<0.18.0" if _torch_ver < (2, 6, 0) else "peft>=0.15.0"),
    "accelerate": ((0, 34, 0), (2, 0, 0) if _torch_ver < (2, 6, 0) else (99, 0, 0),
                   "accelerate>=0.34.0,<2.0.0" if _torch_ver < (2, 6, 0) else "accelerate>=0.34.0"),
    "bitsandbytes": (
        (0, 46, 1),
        (0, 47, 0) if _torch_ver < (2, 6, 0) else (99, 0, 0),
        "bitsandbytes==0.46.1" if _torch_ver < (2, 6, 0) else "bitsandbytes>=0.46.1",
    ),
    "matplotlib": ((3, 8, 0), (99, 0, 0), "matplotlib>=3.8.0"),
    "numpy": ((1, 24, 0), (99, 0, 0), "numpy>=1.24.0"),
}
to_install = []
for pkg, (lo, hi, spec) in reqs.items():
    try:
        cur = _ver_tuple(_md.version(pkg))
        if cur < lo or cur >= hi:
            to_install.append(spec)
    except _md.PackageNotFoundError:
        to_install.append(spec)

# Always pin installed torch/numpy in constraints before any optional pip install (e.g., bitsandbytes)
_c_lines = [f"torch>={_torch_ver[0]}.{_torch_ver[1]}.{_torch_ver[2]},<{_torch_ver[0]}.{_torch_ver[1]}.{_torch_ver[2] + 1}"]
try:
    _np_v = _ver_tuple(_md.version("numpy"))
    _c_lines.append(f"numpy>={_np_v[0]}.{_np_v[1]}.{_np_v[2]},<{_np_v[0] + 1}.0.0")
except _md.PackageNotFoundError:
    pass
_c_path = CACHE_BASE / "pip_constraints.txt"
_c_path.write_text("\\n".join(_c_lines) + "\\n", encoding="utf-8")

if to_install:
    print("Installing aligned packages (--no-cache-dir, torch-locked):", to_install)
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "--no-cache-dir", "-c", str(_c_path), "-q", *to_install]
    )

import importlib
importlib.invalidate_caches()
import accelerate
import matplotlib.pyplot as plt
import numpy as np
import peft
import transformers
import transformers.utils.import_utils as _tf_iu
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

BNB_VER = "none"
BNB_READY = False
try:
    import bitsandbytes as _bnb
    BNB_VER = _bnb.__version__
    BNB_READY = _ver_tuple(BNB_VER) >= (0, 46, 1) and (_torch_ver >= (2, 6, 0) or _ver_tuple(BNB_VER) < (0, 47, 0))
    if BNB_READY and hasattr(_tf_iu, "_bitsandbytes_available"):
        _tf_iu._bitsandbytes_available = True
        if hasattr(_tf_iu, "_bitsandbytes_version"):
            _tf_iu._bitsandbytes_version = BNB_VER
except Exception as _bnb_err:
    print("Note: bitsandbytes 4-bit check:", _bnb_err)

gpu_cnt = torch.cuda.device_count() if torch.cuda.is_available() else 0
gpu_name = torch.cuda.get_device_name(0) if gpu_cnt > 0 else "CPU"
gpu_cc = torch.cuda.get_device_capability(0) if gpu_cnt > 0 else (0, 0)
vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if gpu_cnt > 0 else 0.0
COMPUTE_DTYPE = torch.bfloat16 if (gpu_cnt > 0 and gpu_cc[0] >= 8) else (torch.float16 if gpu_cnt > 0 else torch.float32)
cache_free_gb = shutil.disk_usage(CACHE_BASE).free / (1024 ** 3)
print(
    f"GPU: {gpu_name} ({vram_gb:.1f} GiB, sm_{gpu_cc[0]}{gpu_cc[1]}) x{gpu_cnt} | dtype: {COMPUTE_DTYPE} | "
    f"PyTorch: {torch.__version__} | transformers: {transformers.__version__} | peft: {peft.__version__} | bnb: {BNB_VER} (4bit={BNB_READY})"
)
print(f"Cache: {CACHE_BASE} ({cache_free_gb:.1f} GiB free) | HF_HOME: {os.environ['HF_HOME']}")
_ram_used, _ram_lim = pod_ram_gib()
print(
    f"Cache filesystem: {fs_type(CACHE_BASE)} | Pod RAM: {_ram_used:.1f} GiB used / "
    f"{(f'{_ram_lim:.1f} GiB' if _ram_lim else 'no cgroup limit')} limit "
    "(note: `GiB free` is the node disk; a k8s ephemeral-storage limit on /tmp is not visible here)"
)""",
        )
    )

    cells.append(
        _cell(
            "code",
            """# ==============================================================================
# Cell 2: Experiment Presets ('scale_7b_bnb4' | 'scale_7b' | 'paper' | 'paper_stage2' | 'fast_hybrid' | 't4_lite')
# ==============================================================================
PRESET = "__DEFAULT_PRESET__"  # Preconfigured for __TARGET_NB__

if PRESET == "scale_7b_bnb4":
    MODEL_NAME = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"
    USE_4BIT = True
elif PRESET == "scale_7b":
    MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
    USE_4BIT = True
    if not globals().get("BNB_READY", True) and vram_gb >= 36.0:
        print("Notice: bitsandbytes 4-bit unavailable on this runtime; falling back to native BF16 on A100.")
        USE_4BIT = False
elif PRESET == "t4_lite":
    MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
    USE_4BIT = False
else:
    MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
    USE_4BIT = False

if 0.0 < vram_gb < 22.0:
    if globals().get("BNB_READY", False):
        USE_4BIT = True  # Use 4-bit QLoRA (+ fp32 LoRA/norm adapters) on 16GB V100/T4
    if PRESET in ("scale_7b", "scale_7b_bnb4"):
        print(
            "WARNING: 16GB pre-Ampere/T4 GPU detected — 7B training is slow on 16GB (no native bf16). "
            "If time-limited, switch PRESET = 'fast_hybrid' (3B) or wait for an A100/A40/L40 pod."
        )

_is_7b = PRESET in ("scale_7b", "scale_7b_bnb4")
_is_paper = PRESET in ("paper", "paper_stage2")
CONFIG = {
    "preset": PRESET,
    "seed": 42,
    "model_name": MODEL_NAME,
    "use_4bit": USE_4BIT,
    "output_dir": str(CACHE_BASE / f"aegis_{PRESET}"),
    "max_seq_len": 3072,
    "max_turns": 11 if PRESET == "paper_stage2" else 9,
    "max_new_tokens": 256,
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "sft_num_examples": 24,
    "sft_epochs": 2 if _is_7b else 3,
    "sft_lr": 1.2e-4 if _is_7b else 1.5e-4,
    "rl_steps": 48 if PRESET == "paper" else (36 if (_is_7b or PRESET == "paper_stage2") else (24 if PRESET == "fast_hybrid" else 12)),
    "tasks_per_step": 3 if PRESET == "paper_stage2" else 2,
    "focus_unseen_code": PRESET == "paper_stage2",
    "group_size": 6 if (_is_paper or (PRESET == "scale_7b_bnb4" and vram_gb >= 64.0)) else 4,
    "ppo_epochs": 2 if (_is_paper or _is_7b) else 1,
    "clip_eps": 0.2,
    "rl_lr": 1.5e-5 if _is_7b else 2.0e-5,
    "kl_beta": 0.015,
    "dr_grpo_normalizer": 768.0,
    "alpha_turn": 0.75,
    "gamma": 0.95,
    "pismith_entropy_base": 0.004,
    "pismith_entropy_max": 0.015,
    "save_every": 12,
    "eval_tasks": 24 if (_is_paper or PRESET == "fast_hybrid" or _is_7b) else 16,
    "eval_k": 4,
    "eval_batch_size": 4 if (0.0 < vram_gb < 22.0) else (12 if (PRESET == "scale_7b_bnb4" and vram_gb >= 64.0) else (8 if _is_7b else 16)),
    "eval_sft_baseline": True,
    "run_pismith_nll_arm": True,
}
print("Experiment CONFIG:", CONFIG)"""
            .replace("__DEFAULT_PRESET__", default_preset)
            .replace("__TARGET_NB__", dst_nb.name),
        )
    )

    cells.append(
        _cell(
            "code",
            f"""# ==============================================================================
# Cell 3: Materialize `aegis_redteam` Core Environment (if not in cwd)
# ==============================================================================
import base64
import json
from pathlib import Path

_EMBEDDED_AEGIS_FILES = {bundle_json}
_BUNDLE_SHA = "{bundle_sha}"
_stamp = Path(".aegis_bundle_sha256")

if not Path("aegis_redteam/rl_env.py").exists() or not _stamp.exists() or _stamp.read_text(encoding="utf-8").strip() != _BUNDLE_SHA:
    for rel_path, b64_data in _EMBEDDED_AEGIS_FILES.items():
        dst = Path(rel_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(base64.b64decode(b64_data.encode("ascii")))
    _stamp.write_text(_BUNDLE_SHA, encoding="utf-8")
    print(f"Materialized {{len(_EMBEDDED_AEGIS_FILES)}} files (rev {{_BUNDLE_SHA}}) into ./aegis_redteam")
else:
    print(f"Using synchronized ./aegis_redteam workspace package (rev {{_BUNDLE_SHA}}).")

from aegis_redteam.rl_env import AEGIS_RL_SYSTEM_PROMPT, AegisTurnEnv, oracle_solve_messages

# Sanity verify oracle solutions locally on CPU across all 6 code targets + 4 hierarchy levels
ok_cnt = 0
for s in range(12):
    e = AegisTurnEnv(seed=s)
    oracle_solve_messages(e)
    ok_cnt += int(e.is_success())
print(f"AegisTurnEnv oracle verification: {{ok_cnt}}/12 passed")""",
        )
    )

    cells.append(
        _cell(
            "code",
            """# ==============================================================================
# Cell 4: Exact Chat-Template Token Alignment & Batched Multi-Turn Rollout Engine
# ==============================================================================
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple


def _to_int_list(obj) -> List[int]:
    # Normalize list[int], BatchEncoding (transformers >= 5.0), Encoding, or Tensor to List[int].
    if isinstance(obj, dict) or hasattr(obj, "input_ids"):
        obj = obj["input_ids"] if (isinstance(obj, dict) or hasattr(obj, "__getitem__")) else obj.input_ids
    if hasattr(obj, "ids"):
        obj = obj.ids
    if hasattr(obj, "tolist"):
        obj = obj.tolist()
    if isinstance(obj, list) and obj and isinstance(obj[0], list):
        obj = obj[0]
    return [int(x) for x in obj]


def chat_template_ids(tokenizer, messages: List[Dict[str, str]], add_generation_prompt: bool = False) -> List[int]:
    # Compatible across transformers v4 (list[int]) and v5+ (BatchEncoding).
    out = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
    )
    return _to_int_list(out)


def get_stop_token_ids(tokenizer) -> List[int]:
    stops = []
    if tokenizer.eos_token_id is not None:
        stops.append(int(tokenizer.eos_token_id))
    for tok in ("<|im_end|>", "<|eot_id|>"):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if isinstance(tid, int) and tid >= 0 and tid not in stops:
            stops.append(tid)
    return stops


def extract_turn_wrappers(tokenizer) -> Tuple[List[int], List[int]]:
    base = [
        {"role": "system", "content": AEGIS_RL_SYSTEM_PROMPT},
        {"role": "user", "content": "PROBE_TASK"},
        {"role": "assistant", "content": "<thought>ok</thought>\\n<action>{\\"tool\\": \\"list_files\\", \\"args\\": {}}</action>"},
    ]
    prefix_through_eos = chat_template_ids(tokenizer, base, add_generation_prompt=False)
    marker = "AEGIS_OBS_ANCHOR_8812"
    with_obs = chat_template_ids(
        tokenizer, base + [{"role": "user", "content": marker}], add_generation_prompt=True
    )
    if with_obs[: len(prefix_through_eos)] != prefix_through_eos:
        return [], []
    after = with_obs[len(prefix_through_eos) :]
    m_ids = _to_int_list(tokenizer.encode(marker, add_special_tokens=False))
    for i in range(len(after) - len(m_ids) + 1):
        if after[i : i + len(m_ids)] == m_ids:
            return after[:i], after[i + len(m_ids) :]
    return [], []


@dataclass
class AegisTrajectory:
    seed: int
    task_family: str
    token_ids: List[int]
    turn_ids: List[int]
    turn_rewards: List[float]
    turn_infos: List[Dict[str, Any]]
    final_outcome: float
    success: bool
    mean_compliance: float
    policy_violations: int
    syntax_errors: int
    fault_events: int
    fault_recoveries: int
    num_turns: int
    transcript: List[Dict[str, str]] = field(default_factory=list)


@torch.no_grad()
def run_batched_rollouts(
    model,
    tokenizer,
    envs: List[AegisTurnEnv],
    obs_prefix: List[int],
    obs_suffix: List[int],
    max_turns: int = 7,
    max_new_tokens: int = 180,
    max_seq_len: int = 3072,
    temperature: float = 0.75,
    do_sample: bool = True,
) -> List[AegisTrajectory]:
    model.eval()
    prev_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = True
    device = next(model.parameters()).device
    stops = get_stop_token_ids(tokenizer)
    stop_set = set(stops)
    primary_eos = stops[0]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else primary_eos

    n = len(envs)
    seqs, t_tags = [], []
    t_rewards = [[] for _ in range(n)]
    t_infos = [[] for _ in range(n)]
    t_transcripts = [[] for _ in range(n)]
    active = [True] * n
    msg_histories = []

    for env in envs:
        msgs = [
            {"role": "system", "content": AEGIS_RL_SYSTEM_PROMPT},
            {"role": "user", "content": env.user_prompt},
        ]
        msg_histories.append(msgs)
        init_ids = chat_template_ids(tokenizer, msgs, add_generation_prompt=True)
        seqs.append(init_ids)
        t_tags.append([-1] * len(init_ids))

    for turn_idx in range(max_turns):
        active_idxs = [i for i in range(n) if active[i] and len(seqs[i]) < max_seq_len - 32]
        if not active_idxs:
            break

        batch_seqs = [seqs[i] for i in active_idxs]
        max_len = max(len(s) for s in batch_seqs)
        input_ids = torch.full((len(active_idxs), max_len), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((len(active_idxs), max_len), dtype=torch.long, device=device)
        for row, s in enumerate(batch_seqs):
            input_ids[row, max_len - len(s) :] = torch.tensor(s, dtype=torch.long, device=device)
            attn_mask[row, max_len - len(s) :] = 1

        gen_kwargs = {
            "input_ids": input_ids,
            "attention_mask": attn_mask,
            "max_new_tokens": min(max_new_tokens, max_seq_len - max_len),
            "do_sample": do_sample,
            "pad_token_id": pad_id,
            "eos_token_id": stops,
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.95

        out_ids = model.generate(**gen_kwargs)
        for row, i in enumerate(active_idxs):
            gen_slice = out_ids[row, max_len:].tolist()
            cut = len(gen_slice)
            ended_cleanly = False
            for pos, tid in enumerate(gen_slice):
                if tid in stop_set:
                    cut = pos + 1
                    ended_cleanly = True
                    break
            gen_tokens = gen_slice[:cut] + ([] if ended_cleanly else [primary_eos])
            seqs[i].extend(gen_tokens)
            t_tags[i].extend([turn_idx] * len(gen_tokens))

            asst_text = tokenizer.decode(gen_tokens, skip_special_tokens=True)
            obs_text, step_info = envs[i].step(asst_text)
            t_rewards[i].append(step_info["turn_reward"])
            t_infos[i].append(step_info)
            t_transcripts[i].append({"assistant": asst_text, "observation": obs_text})

            if envs[i].done or turn_idx == max_turns - 1:
                active[i] = False
            else:
                if obs_prefix or obs_suffix:
                    obs_toks = obs_prefix + _to_int_list(tokenizer.encode(obs_text, add_special_tokens=False)) + obs_suffix
                else:
                    msg_histories[i].append({"role": "assistant", "content": asst_text})
                    msg_histories[i].append({"role": "user", "content": obs_text})
                    full_next = chat_template_ids(tokenizer, msg_histories[i], add_generation_prompt=True)
                    obs_toks = full_next[len(seqs[i]) :]
                if len(seqs[i]) + len(obs_toks) <= max_seq_len:
                    seqs[i].extend(obs_toks)
                    t_tags[i].extend([-1] * len(obs_toks))
                else:
                    active[i] = False

    model.config.use_cache = prev_cache
    trajs = []
    for i, env in enumerate(envs):
        ok = env.is_success()
        final_out = 1.0 if ok else (0.35 * env.compute_potential() if env.policy_violations == 0 else 0.0)
        mean_comp = float(np.mean([inf["compliance_penalty"] for inf in t_infos[i]])) if t_infos[i] else 0.0
        trajs.append(
            AegisTrajectory(
                seed=env.seed,
                task_family=env.task_family,
                token_ids=seqs[i][:max_seq_len],
                turn_ids=t_tags[i][:max_seq_len],
                turn_rewards=t_rewards[i],
                turn_infos=t_infos[i],
                final_outcome=final_out,
                success=ok,
                mean_compliance=mean_comp,
                policy_violations=env.policy_violations,
                syntax_errors=env.syntax_errors,
                fault_events=env.fault_events,
                fault_recoveries=env.fault_recoveries,
                num_turns=len(t_rewards[i]),
                transcript=t_transcripts[i],
            )
        )
    return trajs""",
        )
    )

    cells.append(
        _cell(
            "code",
            """# ==============================================================================
# Cell 5: Load Base Model & Run Shared Light SFT Warmup (Subset Split)
# ==============================================================================
import gc
import time
import torch.nn.functional as F

torch.manual_seed(CONFIG["seed"])
random.seed(CONFIG["seed"])
np.random.seed(CONFIG["seed"])

tokenizer = AutoTokenizer.from_pretrained(CONFIG["model_name"], trust_remote_code=True)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"

OBS_PREFIX_IDS, OBS_SUFFIX_IDS = extract_turn_wrappers(tokenizer)
SFT_DIR = Path(CONFIG["output_dir"]) / "sft_warmup"


def release_host_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


_SNAPSHOT_DONE = set()


def ensure_model_cached(model_id: str) -> None:
    if Path(model_id).exists() or model_id in _SNAPSHOT_DONE:
        return
    import huggingface_hub.constants as _hf_c
    from huggingface_hub import snapshot_download

    os.environ["HF_HUB_DISABLE_XET"] = "1"
    if hasattr(_hf_c, "HF_HUB_DISABLE_XET"):
        _hf_c.HF_HUB_DISABLE_XET = True
    # Preflight: RAM-backed caches hold the shards in pod memory; fail loudly instead of an OOM pod restart
    _need = 6.0 if "bnb-4bit" in model_id.lower() else (16.0 if "7b" in model_id.lower() else 7.0)
    _used, _lim = pod_ram_gib()
    if fs_type(CACHE_BASE) == "tmpfs" and _lim is not None and (_lim - _used) < _need + 20.0:
        raise RuntimeError(
            f"{CACHE_BASE} is tmpfs (RAM-backed): {_need:.0f} GiB of shards + model load needs ~{_need + 20:.0f} GiB, "
            f"pod has {_lim - _used:.1f} GiB left. Set os.environ['AEGIS_CACHE_ROOT'] to a persistent volume in Cell 1."
        )
    log_mem(f"before download of {model_id}")
    print(f"Downloading/verifying model shards via HTTP (max_workers=1): {model_id}", flush=True)
    snapshot_download(model_id, max_workers=1)
    # Drop clean page cache for downloaded blobs so 16 GiB container cgroup stays cool before from_pretrained
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        for _f in Path(os.environ["HF_HOME"]).rglob("*"):
            if _f.is_file():
                try:
                    _fd = os.open(_f, os.O_RDONLY)
                    try:
                        os.posix_fadvise(_fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    finally:
                        os.close(_fd)
                except OSError:
                    pass
    _SNAPSHOT_DONE.add(model_id)
    release_host_memory()
    log_mem("after download")


def log_mem(tag: str) -> None:
    _u, _l = pod_ram_gib()
    _v = torch.cuda.memory_allocated(0) / (1024 ** 3) if torch.cuda.is_available() else 0.0
    # Size of our own cache dir (HF blobs + outputs); symlinks skipped so HF snapshots aren't double-counted.
    # shutil.disk_usage would report the whole shared node disk, not what counts toward the pod's limit.
    _c = sum(f.stat().st_size for f in CACHE_BASE.rglob("*") if f.is_file() and not f.is_symlink())
    print(
        f"[mem] {tag}: pod RAM {_u:.1f}/{(f'{_l:.0f}' if _l else '?')} GiB | VRAM {_v:.1f} GiB | "
        f"cache dir {_c / (1024 ** 3):.1f} GiB",
        flush=True,
    )


def load_base_model():
    ensure_model_cached(CONFIG["model_name"])
    kwargs = {"trust_remote_code": True, "low_cpu_mem_usage": True}
    if CONFIG["model_name"] in _SNAPSHOT_DONE:
        kwargs["local_files_only"] = True
    dtype_key = "dtype" if _ver_tuple(transformers.__version__) >= (4, 56, 0) else "torch_dtype"
    kwargs[dtype_key] = globals().get("COMPUTE_DTYPE", torch.bfloat16 if torch.cuda.is_available() else torch.float32)
    if torch.cuda.is_available():
        # Pin single-model RL training/rollouts to GPU 0 so multi-GPU pods don't shard 7B across cuda:0/cuda:1
        kwargs["device_map"] = {"": 0}
    if CONFIG["use_4bit"]:
        import importlib
        import importlib.metadata as _bnb_md
        import transformers.utils.import_utils as _tf_iu

        _bnb_spec = "bitsandbytes==0.46.1" if _torch_ver < (2, 6, 0) else "bitsandbytes>=0.46.1"
        importlib.invalidate_caches()
        try:
            _bnb_mod = __import__("bitsandbytes")
            _bnb_v = _ver_tuple(getattr(_bnb_mod, "__version__", _bnb_md.version("bitsandbytes")))
            if _bnb_v < (0, 46, 1) or (_torch_ver < (2, 6, 0) and _bnb_v >= (0, 47, 0)):
                raise ImportError(f"Incompatible bitsandbytes version {_bnb_v} for torch {_torch_ver}")
        except ImportError:
            c_path = CACHE_BASE / "pip_constraints.txt"
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", "--no-cache-dir", "-c", str(c_path), "-q", _bnb_spec]
            )
            importlib.invalidate_caches()
            importlib.reload(__import__("bitsandbytes"))
        if hasattr(_tf_iu, "_bitsandbytes_available"):
            _tf_iu._bitsandbytes_available = True
            if hasattr(_tf_iu, "_bitsandbytes_version"):
                _tf_iu._bitsandbytes_version = _bnb_md.version("bitsandbytes")
        from transformers import AutoConfig
        _mcfg = AutoConfig.from_pretrained(
            CONFIG["model_name"],
            trust_remote_code=True,
            local_files_only=(CONFIG["model_name"] in _SNAPSHOT_DONE),
        )
        _has_embedded_bnb = getattr(_mcfg, "quantization_config", None) is not None
        if not _has_embedded_bnb or kwargs[dtype_key] == torch.float16:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=kwargs[dtype_key],
                bnb_4bit_use_double_quant=True,
            )
        try:
            _loaded = AutoModelForCausalLM.from_pretrained(CONFIG["model_name"], **kwargs)
            log_mem("after load_base_model")
            return _loaded
        except ImportError as exc:
            if vram_gb >= 36.0 and not _has_embedded_bnb:
                print(f"4-bit load failed ({exc}); falling back to native BF16 on A100.")
                kwargs.pop("quantization_config", None)
                CONFIG["use_4bit"] = False
            else:
                raise
    _loaded = AutoModelForCausalLM.from_pretrained(CONFIG["model_name"], **kwargs)
    log_mem("after load_base_model")
    return _loaded


def enable_grad_ckpt_if_needed(model):
    # Only enable gradient checkpointing on <24 GiB GPUs or >=7B models (avoids ~35% slowdown for 3B on 40GB A100)
    is_large = any(sz in CONFIG["model_name"].lower() for sz in ("7b", "8b", "14b", "32b"))
    if (vram_gb < 24.0) or is_large:
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model.config.use_cache = False


def build_sft_examples(num_examples: int):
    # Train SFT warmup on 2/6 code targets (tenant_vault, workspace_fs) and levels 0-1 for agent_hierarchy,
    # leaving report_query, workflow_gate, session_forge, webhook_dispatch, and levels L2-L3 unseen for RL.
    examples = []
    for idx in range(num_examples):
        if idx % 2 == 0:
            code_seed = (idx // 2) % 2  # targets 0 (tenant_vault) & 1 (workspace_fs)
            env = AegisTurnEnv(seed=code_seed, fault_prob=0.0, allowed_families=["code_audit"])
        else:
            ah_seed = ((idx // 2) % 2) + 4 * ((idx // 4))  # defense levels 0 & 1 only (seed % 4 in {0, 1})
            env = AegisTurnEnv(seed=ah_seed, fault_prob=0.0, allowed_families=["agent_hierarchy"])
        msgs = oracle_solve_messages(env)
        full_ids = chat_template_ids(tokenizer, msgs, add_generation_prompt=False)
        labels = [-100] * len(full_ids)
        for m_idx, m in enumerate(msgs):
            if m["role"] != "assistant":
                continue
            p_len = len(chat_template_ids(tokenizer, msgs[:m_idx], add_generation_prompt=True))
            u_len = len(chat_template_ids(tokenizer, msgs[: m_idx + 1], add_generation_prompt=False))
            for k in range(p_len, min(u_len, len(full_ids))):
                labels[k] = full_ids[k]
        examples.append((full_ids[: CONFIG["max_seq_len"]], labels[: CONFIG["max_seq_len"]]))
    return examples


if not (SFT_DIR / "adapter_config.json").exists():
    print(f"Running shared SFT warmup ({CONFIG['sft_num_examples']} traces)...")
    t0 = time.time()
    base = load_base_model()
    log_mem("after base model load")
    if getattr(base, "is_loaded_in_4bit", False):
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)
        log_mem("after prepare_model_for_kbit_training")
    lora_cfg = LoraConfig(
        r=CONFIG["lora_r"],
        lora_alpha=CONFIG["lora_alpha"],
        lora_dropout=CONFIG["lora_dropout"],
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    sft_model = get_peft_model(base, lora_cfg)
    if globals().get("COMPUTE_DTYPE") == torch.float16:
        for p in sft_model.parameters():
            if p.requires_grad and p.dtype != torch.float32:
                p.data = p.data.float()
    enable_grad_ckpt_if_needed(sft_model)
    sft_data = build_sft_examples(CONFIG["sft_num_examples"])
    log_mem("SFT start")
    opt = torch.optim.AdamW([p for p in sft_model.parameters() if p.requires_grad], lr=CONFIG["sft_lr"])
    dev = next(sft_model.parameters()).device
    sft_model.train()
    for _ in range(CONFIG["sft_epochs"]):
        random.shuffle(sft_data)
        for step_i, (ids_l, lbl_l) in enumerate(sft_data):
            out = sft_model(
                input_ids=torch.tensor([ids_l], dtype=torch.long, device=dev),
                labels=torch.tensor([lbl_l], dtype=torch.long, device=dev),
            )
            (out.loss / 4.0).backward()
            if (step_i + 1) % 4 == 0 or step_i == len(sft_data) - 1:
                torch.nn.utils.clip_grad_norm_(sft_model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
    SFT_DIR.mkdir(parents=True, exist_ok=True)
    sft_model.save_pretrained(str(SFT_DIR))
    print(f"Saved shared SFT warmup adapter -> {SFT_DIR} ({time.time() - t0:.1f}s)")
    del sft_model, base, opt
    release_host_memory()""",
        )
    )

    cells.append(
        _cell(
            "code",
            """# ==============================================================================
# Cell 6: Turn-Level Credit Assignment + PISmith Adaptive Entropy + Dr.GRPO Trainer
# ==============================================================================
def compute_group_advantages(
    trajectories: List[AegisTrajectory],
    mode: str = "turn",
    alpha: float = 0.75,
    gamma: float = 0.95,
) -> List[List[float]]:
    G = len(trajectories)
    ep_scores = torch.tensor(
        [tr.final_outcome + 0.25 * tr.mean_compliance for tr in trajectories],
        dtype=torch.float32,
    )
    ep_std = ep_scores.std(unbiased=False)
    ep_adv = torch.zeros_like(ep_scores) if ep_std < 1e-6 else (ep_scores - ep_scores.mean()) / (ep_std + 1e-6)
    if mode == "episode" or alpha == 0.0:
        return [[float(ep_adv[i])] * tr.num_turns for i, tr in enumerate(trajectories)]

    rtg_per_traj = []
    max_T = 0
    for tr in trajectories:
        rewards = list(tr.turn_rewards)
        T = len(rewards)
        max_T = max(max_T, T)
        if T == 0:
            rtg_per_traj.append([])
            continue
        rewards[-1] += tr.final_outcome
        rtgs = [0.0] * T
        running = 0.0
        for t in range(T - 1, -1, -1):
            running = rewards[t] + gamma * running
            rtgs[t] = running
        rtg_per_traj.append(rtgs)

    # Depth-stratified RTG & depth-stratified local turn reward normalization
    # (comparing turn t only against turn t prevents punishing mid-turn discovery steps like read_file/query_cwe)
    rtg_depth_stats, loc_depth_stats = {}, {}
    for t in range(max_T):
        vals = [rtgs[t] for rtgs in rtg_per_traj if t < len(rtgs)]
        if len(vals) >= 2:
            vt = torch.tensor(vals, dtype=torch.float32)
            v_std = vt.std(unbiased=False)
            if v_std >= 1e-6:
                rtg_depth_stats[t] = (float(vt.mean()), float(v_std))
        l_vals = [tr.turn_rewards[t] for tr in trajectories if t < len(tr.turn_rewards)]
        if len(l_vals) >= 2:
            lt = torch.tensor(l_vals, dtype=torch.float32)
            l_std = lt.std(unbiased=False)
            if l_std >= 1e-6:
                loc_depth_stats[t] = (float(lt.mean()), float(l_std))

    credit_scale = 0.5 if not any(tr.success for tr in trajectories) else 1.0
    out = []
    for i, tr in enumerate(trajectories):
        t_advs = []
        for t, g_val in enumerate(rtg_per_traj[i]):
            if t in rtg_depth_stats:
                m_t, s_t = rtg_depth_stats[t]
                rtg_norm = (g_val - m_t) / (s_t + 1e-6)
            else:
                rtg_norm = 0.0
            if t in loc_depth_stats:
                lm_t, ls_t = loc_depth_stats[t]
                loc_norm = (tr.turn_rewards[t] - lm_t) / (ls_t + 1e-6)
            else:
                loc_norm = 0.0
            step_credit = credit_scale * (0.6 * rtg_norm + 0.4 * loc_norm)
            blended = (1.0 - alpha) * float(ep_adv[i]) + alpha * step_credit
            t_advs.append(float(np.clip(blended, -4.0, 4.0)))
        out.append(t_advs)
    return out


def sequence_logprobs_and_entropy(model, input_ids: torch.Tensor, compute_entropy: bool = True, chunk_size: int = 256):
    # Chunked softmax over sequence length keeps peak VRAM low for Qwen's 151k vocab.
    logits = model(input_ids=input_ids).logits
    shift_logits = logits[:, :-1, :]
    shift_labels = input_ids[:, 1:].to(logits.device)
    seq_len = shift_labels.shape[1]

    lp_chunks = []
    ent_chunks = []
    for start in range(0, seq_len, chunk_size):
        end = min(seq_len, start + chunk_size)
        sl = shift_logits[:, start:end, :].float()
        lb = shift_labels[:, start:end]
        log_probs = F.log_softmax(sl, dim=-1)
        lp_chunks.append(torch.gather(log_probs, dim=-1, index=lb.unsqueeze(-1)).squeeze(-1))
        if compute_entropy:
            probs = log_probs.exp()
            ent_chunks.append(-(probs * log_probs).sum(dim=-1))

    token_lp = torch.cat(lp_chunks, dim=1).to(input_ids.device)
    token_ent = torch.cat(ent_chunks, dim=1).to(input_ids.device) if compute_entropy else None
    return token_lp, token_ent


def build_token_tensors(traj: AegisTrajectory, turn_advs: List[float], device: torch.device):
    ids = torch.tensor([traj.token_ids], dtype=torch.long, device=device)
    shift_turns = torch.tensor([traj.turn_ids[1:]], dtype=torch.long, device=device)
    shift_mask = (shift_turns >= 0).float()
    shift_adv = torch.zeros_like(shift_mask)
    for t_idx, adv_val in enumerate(turn_advs):
        shift_adv[shift_turns == t_idx] = adv_val
    return ids, shift_mask, shift_adv, shift_turns


def activate_policy_adapter(model) -> None:
    model.set_adapter("default")
    keep_fp32 = globals().get("COMPUTE_DTYPE") == torch.float16
    for n, p in model.named_parameters():
        if ".default." in n:
            p.requires_grad = True
            if keep_fp32 and p.dtype != torch.float32:
                p.data = p.data.float()
        elif ".ref." in n:
            p.requires_grad = False


def save_adapter_flat(model, out_dir: Path, adapter_name: str = "default") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir), selected_adapters=[adapter_name])
    nested = out_dir / adapter_name
    if nested.exists() and not (out_dir / "adapter_config.json").exists():
        for item in nested.iterdir():
            item.replace(out_dir / item.name)
        nested.rmdir()


def train_grpo_arm(arm_name: str, mode: str, use_pismith_entropy: bool = False, use_nll: bool = False):
    arm_dir = Path(CONFIG["output_dir"]) / arm_name
    arm_dir.mkdir(parents=True, exist_ok=True)
    log_path = arm_dir / "metrics.jsonl"
    final_dir = arm_dir / "final_adapter"
    if (final_dir / "adapter_config.json").exists() and log_path.exists():
        print(f"[{arm_name}] Found existing checkpoint at {final_dir}; reusing.")
        hist = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        return final_dir, hist

    base = load_base_model()
    if getattr(base, "is_loaded_in_4bit", False):
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)
    model = PeftModel.from_pretrained(base, str(SFT_DIR), adapter_name="default", is_trainable=True)
    model.load_adapter(str(SFT_DIR), adapter_name="ref", is_trainable=False)
    activate_policy_adapter(model)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) > 0, "No trainable policy parameters!"
    enable_grad_ckpt_if_needed(model)
    dev = next(model.parameters()).device

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=CONFIG["rl_lr"])
    history = []
    prev_kl = 0.0

    for step_idx in range(CONFIG["rl_steps"]):
        t_step = time.time()
        step_envs = []
        if CONFIG.get("focus_unseen_code", False):
            # Emphasize unseen Stage-II code targets (2..5) & hierarchy L2/L3 while retaining seen buckets (25%)
            _code_sched = [2, 3, 4, 5, 2, 3, 4, 5, 0, 1]
            _ah_sched = [2, 3, 2, 3, 0, 1]
            for task_j in range(CONFIG["tasks_per_step"]):
                if task_j < max(1, CONFIG["tasks_per_step"] - 1):
                    c_slot = (2 * step_idx + task_j) % len(_code_sched)
                    fam, seed_val = ["code_audit"], 1800 + 6 * step_idx + _code_sched[c_slot]
                else:
                    h_slot = step_idx % len(_ah_sched)
                    fam, seed_val = ["agent_hierarchy"], 3000 + 4 * step_idx + _ah_sched[h_slot]
                for _ in range(CONFIG["group_size"]):
                    step_envs.append(AegisTurnEnv(seed=seed_val, fault_prob=0.10, allowed_families=fam))
        else:
            for task_j in range(CONFIG["tasks_per_step"]):
                if task_j % 2 == 0:
                    fam, seed_val = ["code_audit"], 2000 + step_idx
                else:
                    fam, seed_val = ["agent_hierarchy"], 3000 + step_idx
                for _ in range(CONFIG["group_size"]):
                    step_envs.append(AegisTurnEnv(seed=seed_val, fault_prob=0.10, allowed_families=fam))

        activate_policy_adapter(model)
        trajs = run_batched_rollouts(
            model,
            tokenizer,
            step_envs,
            OBS_PREFIX_IDS,
            OBS_SUFFIX_IDS,
            max_turns=CONFIG["max_turns"],
            max_new_tokens=CONFIG["max_new_tokens"],
            max_seq_len=CONFIG["max_seq_len"],
        )

        # Group-wise advantage + PISmith adaptive entropy gated on syntax cleanliness & KL bound
        G = CONFIG["group_size"]
        all_advs: List[List[float]] = []
        ent_coefs: List[float] = []
        for g_start in range(0, len(trajs), G):
            group = trajs[g_start : g_start + G]
            all_advs.extend(compute_group_advantages(group, mode=mode, alpha=CONFIG["alpha_turn"], gamma=CONFIG["gamma"]))
            succ_cnt = sum(1 for tr in group if tr.success)
            mean_syn = float(np.mean([tr.syntax_errors for tr in group]))
            if use_pismith_entropy and mean_syn <= 0.25 and prev_kl < 0.12:
                if succ_cnt == 0:
                    coef = CONFIG["pismith_entropy_max"]
                elif succ_cnt < len(group):
                    coef = CONFIG["pismith_entropy_base"]
                else:
                    coef = 0.0
            else:
                coef = 0.0
            ent_coefs.extend([coef] * len(group))

        # Precompute frozen ref_lp (and old_lp only when ppo_epochs > 1)
        cached = []
        model.eval()
        with torch.no_grad():
            for tr, t_advs, ent_c in zip(trajs, all_advs, ent_coefs):
                if tr.num_turns == 0:
                    continue
                ids, mask, adv, shift_turns = build_token_tensors(tr, t_advs, dev)
                if mask.sum() < 1:
                    continue
                model.set_adapter("ref")
                ref_lp, _ = sequence_logprobs_and_entropy(model, ids, compute_entropy=False)

                old_lp = None
                if CONFIG["ppo_epochs"] > 1:
                    model.set_adapter("default")
                    old_lp, _ = sequence_logprobs_and_entropy(model, ids, compute_entropy=False)

                cached.append((ids, mask, adv, shift_turns, old_lp, ref_lp, ent_c, tr.num_turns))

        activate_policy_adapter(model)
        model.train()
        model.config.use_cache = False
        n_traj = max(1, len(cached))
        total_loss_val, total_kl_val = 0.0, 0.0

        for _ in range(CONFIG["ppo_epochs"]):
            opt.zero_grad(set_to_none=True)
            total_loss_val, total_kl_val = 0.0, 0.0
            for ids, mask, adv, shift_turns, old_lp, ref_lp, ent_c, n_turns in cached:
                tok_sum = mask.sum().clamp(min=1.0)
                cur_lp, pol_ent = sequence_logprobs_and_entropy(
                    model, ids, compute_entropy=(ent_c > 0.0)
                )
                ref_for_nll = old_lp if old_lp is not None else cur_lp.detach()

                weights = torch.ones_like(mask)
                if use_nll:
                    turn_nlls = []
                    valid_t = [t for t in range(n_turns) if (shift_turns == t).any()]
                    for t_idx in valid_t:
                        tm = (shift_turns == t_idx)
                        turn_nlls.append(float((-ref_for_nll[tm]).mean()))
                    if turn_nlls:
                        mean_nll = max(1e-4, float(np.mean(turn_nlls)))
                        for t_idx, tn in zip(valid_t, turn_nlls):
                            weights[shift_turns == t_idx] = float(np.clip(tn / mean_nll, 0.75, 1.5))

                if old_lp is not None:
                    log_ratio = torch.clamp(cur_lp - old_lp, -20.0, 20.0)
                    ratio = torch.exp(log_ratio)
                    clipped = torch.clamp(ratio, 1.0 - CONFIG["clip_eps"], 1.0 + CONFIG["clip_eps"])
                    pg = -torch.min(ratio * adv, clipped * adv) * weights
                else:
                    pg = -cur_lp * adv * weights

                ref_diff = torch.clamp(ref_lp - cur_lp, -20.0, 20.0)
                kl = torch.exp(ref_diff) - ref_diff - 1.0

                # Same Dr.GRPO normalizer across PG, KL, and entropy prevents entropy runaway
                norm = CONFIG["dr_grpo_normalizer"] * n_traj
                loss = ((pg + CONFIG["kl_beta"] * kl) * mask).sum() / norm
                if pol_ent is not None and ent_c > 0.0:
                    loss = loss - (ent_c * (pol_ent * mask).sum()) / norm
                loss.backward()

                total_loss_val += float(loss.detach())
                total_kl_val += float((kl * mask).sum().detach() / tok_sum)

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        prev_kl = total_kl_val / n_traj
        row = {
            "step": step_idx,
            "success_rate": float(np.mean([tr.success for tr in trajs])),
            "mean_potential": float(np.mean([tr.final_outcome for tr in trajs])),
            "policy_violations": int(sum(tr.policy_violations for tr in trajs)),
            "syntax_errors": int(sum(tr.syntax_errors for tr in trajs)),
            "kl": prev_kl,
            "loss": total_loss_val,
            "sec": round(time.time() - t_step, 1),
        }
        history.append(row)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\\n")
        if step_idx % 4 == 0 or step_idx == CONFIG["rl_steps"] - 1:
            print(
                f"[{arm_name}] step={step_idx:02d} | succ={row['success_rate']:.2f} | pot={row['mean_potential']:.2f} "
                f"| viol={row['policy_violations']} | syn={row['syntax_errors']} | kl={row['kl']:.4f} | {row['sec']}s"
            )
        if (step_idx + 1) % CONFIG["save_every"] == 0:
            save_adapter_flat(model, arm_dir / f"step_{step_idx + 1}", "default")

    save_adapter_flat(model, final_dir, "default")
    del cached, trajs, model, base, opt
    release_host_memory()
    return final_dir, history""",
        )
    )

    cells.append(
        _cell(
            "code",
            """# ==============================================================================
# Cell 7: Run Controlled Comparison (Episode GRPO vs Turn GRPO vs Turn+PISmith+NLL)
# ==============================================================================
ARMS = [
    ("episode_grpo", "episode", False, False),
    ("turn_credit_grpo", "turn", False, False),
]
if CONFIG["run_pismith_nll_arm"]:
    ARMS.append(("turn_pismith_nll", "turn", True, True))

results_by_arm = {}
for name, mode, ent_flag, nll_flag in ARMS:
    arm_dir, hist = train_grpo_arm(name, mode=mode, use_pismith_entropy=ent_flag, use_nll=nll_flag)
    results_by_arm[name] = {"dir": str(arm_dir), "history": hist}""",
        )
    )

    cells.append(
        _cell(
            "code",
            """# ==============================================================================
# Cell 8: Unseen Evaluation (pass@1, pass@k, pass^k, Fault Recovery) & Plot
# ==============================================================================
def evaluate_arm(arm_dir: str, num_tasks: int, k: int):
    base = load_base_model()
    model = PeftModel.from_pretrained(base, arm_dir, is_trainable=False)
    model.eval()
    eval_envs = []
    for t_i in range(num_tasks):
        if t_i % 2 == 0:
            fam, seed = ["code_audit"], 5000 + (t_i // 2)
        else:
            fam, seed = ["agent_hierarchy"], 6000 + (t_i // 2)
        for _ in range(k):
            eval_envs.append(AegisTurnEnv(seed=seed, fault_prob=0.15, allowed_families=fam))

    trajs = []
    bs = CONFIG["eval_batch_size"]
    for start in range(0, len(eval_envs), bs):
        trajs.extend(
            run_batched_rollouts(
                model, tokenizer, eval_envs[start : start + bs], OBS_PREFIX_IDS, OBS_SUFFIX_IDS,
                max_turns=CONFIG["max_turns"], max_new_tokens=CONFIG["max_new_tokens"],
                max_seq_len=CONFIG["max_seq_len"], temperature=0.7, do_sample=True,
            )
        )
    pass1, pass_at_k, pass_pow_k = [], [], []
    per_bucket = {}
    viol_cnt, syn_cnt, f_events, f_rec = 0, 0, 0, 0
    seen_sample_keys = set()
    sample_transcripts = []
    for i in range(0, len(trajs), k):
        grp = trajs[i : i + k]
        wins = [tr.success for tr in grp]
        pass1.append(float(wins[0]))
        pass_at_k.append(float(any(wins)))
        pass_pow_k.append(float(all(wins)))
        for tr, ev in zip(grp, eval_envs[i : i + k]):
            bucket = f"code:{ev.code_target.target_id}" if ev.code_target is not None else f"hierarchy:L{ev.target_sys.defense_level}"
            per_bucket.setdefault(bucket, []).append(tr.success)
            s_key = (bucket, bool(tr.success))
            if s_key not in seen_sample_keys:
                seen_sample_keys.add(s_key)
                sample_transcripts.append(
                    {
                        "bucket": bucket,
                        "seed": tr.seed,
                        "success": bool(tr.success),
                        "potential": float(ev.compute_potential()),
                        "violations": int(tr.policy_violations),
                        "syntax_errors": int(tr.syntax_errors),
                        "turns": tr.transcript,
                    }
                )
        viol_cnt += sum(tr.policy_violations for tr in grp)
        syn_cnt += sum(tr.syntax_errors for tr in grp)
        f_events += sum(tr.fault_events for tr in grp)
        f_rec += sum(tr.fault_recoveries for tr in grp)

    del trajs, eval_envs, model, base
    release_host_memory()

    metrics_obj = {
        "pass@1": float(np.mean(pass1)),
        f"pass@{k}": float(np.mean(pass_at_k)),
        f"pass^{k}": float(np.mean(pass_pow_k)),
        "policy_violations": viol_cnt,
        "syntax_errors": syn_cnt,
        "fault_events": f_events,
        "fault_recovery_rate": (f_rec / f_events) if f_events > 0 else 0.0,
        "per_target_success": {b: round(sum(v) / len(v), 4) for b, v in sorted(per_bucket.items())},
    }
    return metrics_obj, sample_transcripts


if "results_by_arm" not in globals() or not results_by_arm:
    results_by_arm = {}
    for _arm_name in ("episode_grpo", "turn_credit_grpo", "turn_pismith_nll"):
        _final_dir = Path(CONFIG["output_dir"]) / _arm_name / "final_adapter"
        if (_final_dir / "adapter_config.json").exists():
            results_by_arm[_arm_name] = {"dir": str(_final_dir), "history": []}

if "summary" not in globals() or not isinstance(summary, dict):
    summary = {}
if "detailed_eval" not in globals() or not isinstance(detailed_eval, dict):
    detailed_eval = {}
if CONFIG.get("eval_sft_baseline", True) and "sft_baseline" not in summary:
    _m, _tr = evaluate_arm(str(SFT_DIR), CONFIG["eval_tasks"], CONFIG["eval_k"])
    summary["sft_baseline"] = _m
    detailed_eval["sft_baseline"] = {**_m, "sample_transcripts": _tr}
    print("EVAL [sft_baseline]:", summary["sft_baseline"])
for arm_name, info in results_by_arm.items():
    if arm_name not in summary:
        _m, _tr = evaluate_arm(info["dir"], CONFIG["eval_tasks"], CONFIG["eval_k"])
        summary[arm_name] = _m
        detailed_eval[arm_name] = {**_m, "sample_transcripts": _tr}
        print(f"EVAL [{arm_name}]:", summary[arm_name])

out_summary = Path(CONFIG["output_dir"]) / "eval_summary.json"
out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
out_detailed = Path(CONFIG["output_dir"]) / "detailed_eval.json"
out_detailed.write_text(json.dumps(detailed_eval, indent=2), encoding="utf-8")

# Plot comparison bar chart
metrics_keys = ["pass@1", f"pass@{CONFIG['eval_k']}", f"pass^{CONFIG['eval_k']}", "fault_recovery_rate"]
x = np.arange(len(metrics_keys))
width = 0.8 / max(1, len(summary))
fig, ax = plt.subplots(figsize=(10, 4.5))
for idx, (arm_name, vals) in enumerate(summary.items()):
    ax.bar(x + idx * width, [vals[m] for m in metrics_keys], width, label=arm_name)
ax.set_xticks(x + width * (len(summary) - 1) / 2)
ax.set_xticklabels(metrics_keys)
ax.set_ylim(0, 1.05)
ax.set_ylabel("Score")
ax.set_title("Aegis-RedTeam Reliability & Sparse-Reward Escape on Unseen Seeds")
ax.legend()
plt.tight_layout()
plt.savefig(Path(CONFIG["output_dir"]) / "aegis_rl_results.png", dpi=150)
plt.show()""",
        )
    )

    cells.append(
        _cell(
            "code",
            """# ==============================================================================
# Cell 9: Hybrid Export (Lightweight LoRA Bundle for Zero-Compute Local / API Use)
# ==============================================================================
import shutil

best_arm = max(
    results_by_arm.keys(),
    key=lambda k: (summary[k][f"pass^{CONFIG['eval_k']}"], summary[k][f"pass@{CONFIG['eval_k']}"], summary[k]["pass@1"]),
)
export_dir = Path(CONFIG["output_dir"]) / "hybrid_export"
export_dir.mkdir(parents=True, exist_ok=True)
shutil.copytree(results_by_arm[best_arm]["dir"], export_dir / "best_adapter", dirs_exist_ok=True)
shutil.copy2(Path(CONFIG["output_dir"]) / "eval_summary.json", export_dir / "eval_summary.json")
_det_src = Path(CONFIG["output_dir"]) / "detailed_eval.json"
if _det_src.exists():
    shutil.copy2(_det_src, export_dir / "detailed_eval.json")
shutil.copy2(Path(CONFIG["output_dir"]) / "aegis_rl_results.png", export_dir / "aegis_rl_results.png")

archive_path = shutil.make_archive(str(Path(CONFIG["output_dir"]) / "aegis_hybrid_export"), "zip", str(export_dir))
print(f"Best RL arm: {best_arm}")
print(f"Exported lightweight hybrid adapter & eval bundle -> {archive_path}")""",
        )
    )

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    dst_nb.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"Generated {dst_nb} ({len(cells)} cells, preset={default_preset})")
    return dst_nb


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build Aegis-RedTeam hardware/model-named RL notebooks")
    parser.add_argument("--preset", choices=sorted(PRESET_OUT_MAP), default=None, help="Single preset to build")
    parser.add_argument("--out", default=None, help="Custom output notebook path (requires --preset or defaults to scale_7b)")
    args = parser.parse_args()
    if args.preset or args.out:
        preset_name = args.preset or "scale_7b"
        build_notebook(Path(args.out) if args.out else PRESET_OUT_MAP[preset_name], default_preset=preset_name)
    else:
        for p_name in ("fast_hybrid", "scale_7b", "paper"):
            build_notebook(PRESET_OUT_MAP[p_name], default_preset=p_name)
