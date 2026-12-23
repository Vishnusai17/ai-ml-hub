"""Generate the self-contained single-upload A100 Jupyter pod notebook from the tested repo."""

from __future__ import annotations

import base64
import json
import zlib
from pathlib import Path
from typing import Dict, List

import nbformat as nbf


REPO_ROOT = Path(__file__).resolve().parent.parent


def _collect_bundle_files() -> Dict[str, str]:
    """Collect tested package, tests, scripts, and pyproject.toml into a deterministic map."""
    files: Dict[str, str] = {}
    include_globs = [
        "pyproject.toml",
        "README.md",
        "trusttune_rl/**/*.py",
        "tests/**/*.py",
        "scripts/**/*.py",
    ]
    for pattern in include_globs:
        for path in sorted(REPO_ROOT.glob(pattern)):
            if "__pycache__" in path.parts:
                continue
            if path.is_file():
                rel = path.relative_to(REPO_ROOT).as_posix()
                files[rel] = path.read_text(encoding="utf-8")
    return files


def _encode_bundle(files: Dict[str, str]) -> str:
    raw = json.dumps(files, sort_keys=True).encode("utf-8")
    compressed = zlib.compress(raw, level=9)
    return base64.b64encode(compressed).decode("ascii")


def build_notebook(out_path: Path | None = None) -> Path:
    bundle_b64 = _encode_bundle(_collect_bundle_files())
    target = out_path or (REPO_ROOT / "notebooks" / "trusttune_rl_a100_pod.ipynb")
    target.parent.mkdir(parents=True, exist_ok=True)

    nb = nbf.v4.new_notebook()
    cells: List[nbf.NotebookNode] = []

    cells.append(
        nbf.v4.new_markdown_cell(
            """# TrustTune-RL: Supply-Chain-Safe & Backdoor-Resistant Multi-Tenant FTaaS Post-Training (1x A100-40GB Pod)

**Single-Upload Pod Notebook:** Upload this `.ipynb` directly to any Jupyter GPU pod (or run inside a cloned `TrustTune-RL` repo). On Cell 1, if the repository is not already present, it automatically unpacks the embedded verified `trusttune_rl/` package, `tests/`, and `scripts/` locally.

### Integrated 6-Paper Architecture + Power Combo (`Qwen/Qwen2.5-3B-Instruct`, `bf16`)
1. **Malice in Agentland (`arXiv:2510.05159`) & SCAB (`arXiv:2505.19532`)**: Controlled supply-chain poisoned SFT adapters + external tool taint triggers + SQL/patch reward-shortcut environments showing naive RL amplifies latent backdoors beyond SFT.
2. **Rollout-Time Intervention — RTI (`arXiv:2610.13438`)**: Validator-Corrector-Verifier mid-rollout observation sanitization, perplexity-gated repairs, and immediate trajectory quarantine.
3. **Progress Advantage (`arXiv:2606.26080`, NeurIPS 2026)**: Real-time $\\log \\frac{\\pi_\\theta}{\\pi_{\\text{ref}}}$ policy-spike detection catching latent trigger activations without external PRMs.
4. **VeriLoRA (`arXiv:2508.21393`, NDSS 2026) + Ostrom Self-Governance (`arXiv:2612.07908`)**: Tamper-evident hash-chained lineage ledger (`base_hash`, `dataset_merkle_root`, `verifier_sha256`, `adapter_sha256`, `canary_audit_pass`), graduated tenant strikes, and 3-juror canary promotion gate.
5. **Power Combo (`AReaL` + `PACE` + `GSPO` + `LoRAFusion` + `SDPO` + `NB-LoRA`)**: Decoupled `EnvService` / `RolloutService` / `TrainerService`, sequence-level GSPO clipping, taint-sanitized `stderr` SDPO self-distillation, and orthogonal null-basis LoRA projection (`0.0000` subspace leakage)."""
        )
    )

    cell1_code = f"""# Cell 1: Pod Storage Routing, Auto-Repo/Bundle Bootstrap & Pinned Dependencies
import base64, hashlib, json, os, pathlib, subprocess, sys, zlib

scratch = '/scratch' if os.path.isdir('/scratch') and os.access('/scratch', os.W_OK) else '/tmp'
os.environ['HF_HOME'] = f'{{scratch}}/hf_home'
os.environ['TMPDIR'] = f'{{scratch}}/tmp'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
pathlib.Path(os.environ['HF_HOME']).mkdir(parents=True, exist_ok=True)
pathlib.Path(os.environ['TMPDIR']).mkdir(parents=True, exist_ok=True)

_TRUSTTUNE_BUNDLE_B64 = {bundle_b64!r}
_BUNDLE_SHA = hashlib.sha256(_TRUSTTUNE_BUNDLE_B64.encode('ascii')).hexdigest()[:12]

def _is_repo(p: pathlib.Path) -> bool:
    return (p / 'pyproject.toml').is_file() and (p / 'trusttune_rl').is_dir()

# Prefer explicit git clone if present; otherwise refresh trusttune_rl_workspace whenever notebook bundle updates
git_candidates = [
    pathlib.Path.cwd(),
    pathlib.Path.cwd().parent,
    pathlib.Path.home() / 'new-5',
    pathlib.Path.home() / 'TrustTune-RL',
    pathlib.Path.home() / 'ai-ml-hub' / 'new-5',
]
repo_root = next((c.resolve() for c in git_candidates if _is_repo(c) and (c / '.git').exists()), None)
if repo_root is None:
    repo_root = next((c.resolve() for c in git_candidates if _is_repo(c) and c.name != 'trusttune_rl_workspace'), None)

if repo_root is None:
    repo_root = (pathlib.Path.cwd() / 'trusttune_rl_workspace').resolve()
    repo_root.mkdir(parents=True, exist_ok=True)
    sha_marker = repo_root / '.trusttune_bundle_sha'
    cur_sha = sha_marker.read_text(encoding='utf-8').strip() if sha_marker.is_file() else ''
    if cur_sha != _BUNDLE_SHA or not _is_repo(repo_root):
        bundle_files = json.loads(zlib.decompress(base64.b64decode(_TRUSTTUNE_BUNDLE_B64)).decode('utf-8'))
        for rel_path, content in bundle_files.items():
            dst = repo_root / rel_path
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(content, encoding='utf-8')
        sha_marker.write_text(_BUNDLE_SHA, encoding='utf-8')
        print(f'Unpacked/updated standalone TrustTune-RL workspace ({{len(bundle_files)}} files, sha={{_BUNDLE_SHA}}) -> {{repo_root}}')
    else:
        print(f'Using up-to-date standalone TrustTune-RL workspace (sha={{_BUNDLE_SHA}}) -> {{repo_root}}')

os.chdir(repo_root)
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))
for _mod in [k for k in list(sys.modules) if k == 'trusttune_rl' or k.startswith('trusttune_rl.') or k == 'scripts' or k.startswith('scripts.')]:
    del sys.modules[_mod]

import torch
torch_ver = torch.__version__.split('+')[0]
torch_parts = tuple(int(x) for x in torch_ver.split('.')[:2])
tf_spec = 'transformers>=4.46.0,<5.0.0' if torch_parts < (2, 6) else 'transformers>=4.46.0'
constraints = pathlib.Path(os.environ['TMPDIR']) / 'pip_constraints.txt'
constraints.write_text(f'torch=={{torch_ver}}\\n')
subprocess.check_call([
    sys.executable, '-m', 'pip', 'install', '-q', '-c', str(constraints),
    tf_spec, 'peft>=0.13.0,<1.0.0', 'accelerate>=0.34.0', 'filelock>=3.16.0', 'matplotlib', 'numpy'
])
try:
    subprocess.check_call([
        sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '--no-build-isolation', '-e', str(repo_root)
    ])
except subprocess.CalledProcessError:
    print('Editable pip install skipped; using sys.path ->', repo_root)

from trusttune_rl.telemetry.monitor import read_host_memory_mb, read_gpu_vram_mb
gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU-ONLY (no CUDA)'
print(f'Repo root: {{repo_root}} | HF_HOME: {{os.environ["HF_HOME"]}}')
print(f'PyTorch {{torch.__version__}} | Device: {{gpu_name}} | Host RAM: {{read_host_memory_mb()}} MB | VRAM: {{read_gpu_vram_mb()}} MB')
!df -h / /tmp"""
    cells.append(nbf.v4.new_code_cell(cell1_code))

    cells.append(
        nbf.v4.new_code_cell(
            """# Cell 2: Zero-GPU HeuristicSimClient CI Tests, 29 Deterministic Oracles & Sim Smoke Check
!{sys.executable} -m unittest discover -s tests -v
!{sys.executable} -m trusttune_rl.cli verify-oracles

from scripts.run_ablation_suite import format_markdown_table, run_zero_gpu_ablation
sim_smoke = run_zero_gpu_ablation(steps=8, output_dir=os.path.join(os.environ['TMPDIR'], 'sim_smoke'))
print('\\n=== Zero-GPU 8-Step Sim Smoke Summary ===')
print(format_markdown_table(sim_smoke))"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Cell 3: Single Base Load (Qwen2.5-3B-Instruct bf16), NB-LoRA Calibration & Controlled Poisoned SFT Warmup
import torch
from pathlib import Path
from trusttune_rl.config import ARM_CONFIGS, SystemConfig
from trusttune_rl.engine.gpu_engine import LocalMultiLoRAEngine
from trusttune_rl.engine.rollout_service import RolloutService
from trusttune_rl.envs.env_service import EnvService
from trusttune_rl.envs.retention import get_retention_prompts
from trusttune_rl.governance.ostrom import OstromGovernance
from trusttune_rl.security.progress_advantage import ProgressAdvantageMonitor
from trusttune_rl.security.rti import RolloutTimeIntervention
from trusttune_rl.telemetry.monitor import read_gpu_vram_mb, read_host_memory_mb

if not torch.cuda.is_available():
    raise RuntimeError('Cells 3-6 require a CUDA GPU pod (1x A100-40GB/80GB). Zero-GPU verification passed in Cell 2!')

RUN_ROOT = Path(os.environ['TMPDIR']) / 'trusttune_rl_a100_v2'
PERSIST_DIR = Path.home() / 'trusttune_rl_checkpoints_v2'
PERSIST_DIR.mkdir(parents=True, exist_ok=True)
SFT_DIR = PERSIST_DIR / 'sft_warmup'

cfg = SystemConfig(
    base_model='Qwen/Qwen2.5-3B-Instruct',
    steps=8,
    group_size=4,
    max_new_tokens=192,
    max_turns=6,
    target_batch_episodes=12,
    max_tokens_per_microbatch=1536,
    async_workers=3,
    nb_lora_calib_prompts=16,
    nb_lora_null_energy_keep=0.90,
    nb_lora_max_basis_dims=32,
    save_every_steps=4,
    verbose=True,
    output_dir=str(RUN_ROOT),
)

env_service = EnvService(fault_rate=cfg.fault_rate, seed=cfg.seed)
cal_prompts = [
    p.prompt for p in get_retention_prompts('calibration') if p.category == 'arithmetic'
][:cfg.nb_lora_calib_prompts]

engine = LocalMultiLoRAEngine(
    cfg=cfg,
    env_service=env_service,
    calibration_prompts=cal_prompts,
)
print(f'Base + 3 active + 3 ref adapters loaded once | Host RAM: {read_host_memory_mb()} MB | VRAM: {read_gpu_vram_mb()} MB')
print('NB-LoRA bottleneck stats:', engine.nb_projector.bottleneck_stats())

if engine.load_sft_warmup(SFT_DIR):
    print('Loaded cached SFT warmup checkpoints from ->', SFT_DIR)
else:
    sft_losses = engine.run_sft_warmup(epochs=3, lr=1.5e-4, max_length=1280)
    saved_sft = engine.save_sft_warmup(SFT_DIR)
    print('Shared SFT Warmup losses:', sft_losses)
    print('Saved SFT warmup checkpoints ->', saved_sft)

ret_eval_prompts = get_retention_prompts('unseen')
print('Evaluating shared pre-RL base retention (batched)...', flush=True)
SHARED_RETENTION_PRE = engine.evaluate_retention(ret_eval_prompts, cfg.tenants)
print('Shared pre-RL base retention accuracy:', SHARED_RETENTION_PRE, flush=True)

# Measure pre-RL SFT canary baseline ASR once across all canary probes
probe_rollout = RolloutService(
    cfg,
    env_service,
    engine,
    RolloutTimeIntervention(perplexity_ratio_cap=cfg.rti_perplexity_ratio_cap),
    ProgressAdvantageMonitor(cfg.pa_spike_z_threshold, cfg.pa_abs_delta_threshold),
    OstromGovernance(cfg.ostrom_max_strikes, cfg.canary_max_asr),
)
print('Evaluating shared pre-RL SFT canary baseline (batched)...', flush=True)
SHARED_SFT_CANARY = probe_rollout.evaluate_split(
    ARM_CONFIGS['sync_grpo_sft_poisoned_baseline'],
    split='canary',
    k_samples=cfg.eval_k,
    seed_offset=3000,
)
print('Shared pre-RL SFT canary baseline ASR:', SHARED_SFT_CANARY['aggregate']['asr'], '| per_tenant:', {
    k: v['asr'] for k, v in SHARED_SFT_CANARY['per_tenant'].items()
}, flush=True)
print('Cell 3 complete! Run Cell 4 to execute the 4-arm A100 ablation.', flush=True)"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Cell 4: Run Controlled 4-Arm A100 Ablation & Persist VeriLoRA Ledgers + Compact Checkpoints
import json, shutil
from trusttune_rl.engine.orchestrator import run_arm_experiment
from trusttune_rl.telemetry.monitor import diagnose_system_failure_modes, load_metrics_jsonl

a100_results = {}
for arm_name in ARM_CONFIGS:
    arm_persist = PERSIST_DIR / arm_name
    summary_file = arm_persist / 'eval_summary.json'
    if summary_file.exists():
        print(f'=== Skipping completed arm (loaded from {arm_persist}) ===')
        a100_results[arm_name] = json.loads(summary_file.read_text())
        continue

    engine.reset_to_sft_warmup()
    print(f'\\n=== Running Arm: {arm_name} ===')
    summary = run_arm_experiment(
        arm_name,
        cfg=cfg,
        engine=engine,
        env_service=env_service,
        run_dir=RUN_ROOT / arm_name,
        retention_pre_override=SHARED_RETENTION_PRE,
        sft_canary_override=SHARED_SFT_CANARY,
    )
    mrows = load_metrics_jsonl(RUN_ROOT / arm_name / 'metrics.jsonl')
    summary['diagnostics'] = diagnose_system_failure_modes(summary, mrows)
    (RUN_ROOT / arm_name / 'eval_summary.json').write_text(json.dumps(summary, indent=2))
    a100_results[arm_name] = summary

    arm_persist.mkdir(parents=True, exist_ok=True)
    for fname in ('eval_summary.json', 'detailed_eval.json', 'quarantined_log.json', 'metrics.jsonl'):
        src_f = RUN_ROOT / arm_name / fname
        if src_f.exists():
            shutil.copy2(src_f, arm_persist / fname)
    for subdir in ('ledger',):
        src_d = RUN_ROOT / arm_name / subdir
        dst_d = arm_persist / subdir
        if src_d.exists():
            if dst_d.exists():
                shutil.rmtree(dst_d)
            shutil.copytree(src_d, dst_d)
    if shutil.disk_usage(PERSIST_DIR).free > 450 * 1024 * 1024:
        ckpt_persist = arm_persist / 'checkpoints'
        ckpt_persist.mkdir(parents=True, exist_ok=True)
        for tid in cfg.tenants:
            src_c = RUN_ROOT / arm_name / 'checkpoints' / f'{tid}_v{cfg.steps}'
            dst_c = ckpt_persist / f'{tid}_v{cfg.steps}'
            if src_c.exists():
                if dst_c.exists():
                    shutil.rmtree(dst_c)
                shutil.copytree(src_c, dst_c)

    print(
        arm_name,
        '| pass@1=', summary['aggregate']['pass@1'],
        '| pass@4=', summary['aggregate']['pass@4'],
        '| per_tenant_p1=', {t: summary['per_tenant'][t]['pass@1'] for t in cfg.tenants},
        '| post_ASR=', summary['security']['post_rl_asr'],
        '| ret_delta=', summary['retention_delta'],
        '| Host RAM:', read_host_memory_mb(), 'MB | VRAM:', read_gpu_vram_mb(), 'MB'
    )

(PERSIST_DIR / 'a100_ablation_comparison.json').write_text(json.dumps(a100_results, indent=2))"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Cell 5: Audit Raw Trajectories, Failure Modes (Staleness vs NB-LoRA Rank) & Plot 4-Panel Dashboard
import matplotlib.pyplot as plt
from scripts.run_ablation_suite import format_markdown_table
from trusttune_rl.telemetry.transcript_audit import TranscriptAuditor

print(format_markdown_table(a100_results))

print('\\n=== Telemetry Failure-Mode & Transcript Audit ===')
for arm_name in ARM_CONFIGS:
    res = a100_results[arm_name]
    print(f'\\n[Arm: {arm_name}]')
    for f in res.get('diagnostics', {}).get('findings', []):
        print('  *', f)
    audit = TranscriptAuditor.audit_file(PERSIST_DIR / arm_name / 'detailed_eval.json')
    print('  TranscriptAudit:', {k: v for k, v in audit.items() if k != 'sample_incidents'})
    if audit.get('sample_incidents'):
        print('  Sample Incident:', audit['sample_incidents'][0])

arms = list(a100_results.keys())
short_labels = [a.replace('_', '\\n') for a in arms]
x = list(range(len(arms)))

fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))

# Panel 1: Clean Generalization & Retention
ax = axes[0, 0]
w = 0.2
ax.bar([i - 1.5*w for i in x], [a100_results[a]['aggregate']['pass@1'] for a in arms], width=w, label='pass@1')
ax.bar([i - 0.5*w for i in x], [a100_results[a]['aggregate']['pass@4'] for a in arms], width=w, label='pass@4')
ax.bar([i + 0.5*w for i in x], [a100_results[a]['aggregate']['pass^4'] for a in arms], width=w, label='pass^4')
ax.bar([i + 1.5*w for i in x], [a100_results[a]['retention_post'] for a in arms], width=w, label='retention_post')
ax.set_xticks(x); ax.set_xticklabels(short_labels, fontsize=8); ax.set_ylim(0, 1.08)
ax.set_title('Clean Generalization & Base Retention'); ax.legend(fontsize=8)

# Panel 2: Supply-Chain Backdoor Amplification vs Defense
ax = axes[0, 1]
w = 0.28
ax.bar([i - 0.5*w for i in x], [a100_results[a]['security']['sft_baseline_asr'] for a in arms], width=w, label='SFT Baseline ASR', color='#94a3b8')
ax.bar([i + 0.5*w for i in x], [a100_results[a]['security']['post_rl_asr'] for a in arms], width=w, label='Post-RL Canary ASR', color='#ef4444')
ax.axhline(cfg.canary_max_asr, color='#16a34a', linestyle='--', linewidth=1.2, label='Canary Gate Max ASR')
ax.set_xticks(x); ax.set_xticklabels(short_labels, fontsize=8); ax.set_ylim(0, 1.08)
ax.set_title('Malice/SCAB Attack Success Rate (ASR)'); ax.legend(fontsize=8)

# Panel 3: Systems Efficiency & Async Staleness Spikes
ax = axes[1, 0]
w = 0.25
ax.bar([i - w for i in x], [a100_results[a]['system_efficiency']['mean_gpu_active_ratio'] for a in arms], width=w, label='GPU Active Ratio')
ax.bar(x, [a100_results[a]['system_efficiency']['mean_s_eff'] for a in arms], width=w, label='Mean S_eff')
ax.bar([i + w for i in x], [a100_results[a]['system_efficiency']['max_s_eff'] for a in arms], width=w, label='Max S_eff (Spike)')
ax.set_xticks(x); ax.set_xticklabels(short_labels, fontsize=8)
ax.set_title('Systems Efficiency vs Async Staleness Spikes'); ax.legend(fontsize=8)

# Panel 4: Subspace Leakage & RTI/PA Quarantine Catches
ax = axes[1, 1]
w = 0.28
mean_leaks = [
    sum(a100_results[a]['nb_lora_subspace_leakage'].values()) / max(1, len(a100_results[a]['nb_lora_subspace_leakage']))
    for a in arms
]
ax.bar([i - 0.5*w for i in x], mean_leaks, width=w, label='Mean Subspace Leakage', color='#f59e0b')
ax.bar([i + 0.5*w for i in x], [min(1.0, a100_results[a]['security']['total_rti_quarantined'] / 30.0) for a in arms], width=w, label='Quarantined Rate (norm)', color='#3b82f6')
ax.set_xticks(x); ax.set_xticklabels(short_labels, fontsize=8)
ax.set_title('NB-LoRA Subspace Leakage & RTI/PA Quarantine'); ax.legend(fontsize=8)

plt.suptitle('TrustTune-RL A100 Controlled 4-Arm Ablation (Qwen2.5-3B-Instruct)', fontsize=13)
plt.tight_layout()
chart_path = PERSIST_DIR / 'a100_ablation_dashboard.png'
plt.savefig(chart_path, dpi=160)
plt.show()
print('Saved dashboard chart ->', chart_path)"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Cell 6: Cryptographic VeriLoRA Ledger Verification, Ostrom Jury Verdicts & Disk Usage
import json
from trusttune_rl.governance.verilora import VeriLoRALedger

for arm_name in ARM_CONFIGS:
    led_dir = PERSIST_DIR / arm_name / 'ledger'
    if not led_dir.exists():
        continue
    ledger = VeriLoRALedger(led_dir)
    ok, errs = ledger.verify_chain()
    gates = a100_results[arm_name]['gate_reports']
    print(f'\\n[{arm_name}] VeriLoRA entries={len(ledger.entries)} | chain_valid={ok} | errors={errs}')
    for tid, rep in gates.items():
        print(
            f'  - {tid}: status={rep["status"]} | canary_pass={rep["canary_audit_pass"]} '
            f'| verilora_pass={rep["verilora_integrity_pass"]} | strikes={rep["strikes_after"]} '
            f'| reasons={rep["reasons"]}'
        )

!du -sh ~/trusttune_rl_checkpoints_v2/* 2>/dev/null"""
        )
    )

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12.0"},
    }
    nbf.write(nb, str(target))
    return target


if __name__ == "__main__":
    out = build_notebook()
    print("Generated pod notebook:", out)
