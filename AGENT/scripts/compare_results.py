"""Compare all sorted experiment runs split into `results/bf16/` and `results/4bit/`."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_DIR = ROOT / "results"
PRECISION_GROUPS = ("bf16", "4bit")
ARM_ORDER = ("sft_baseline", "episode_grpo", "turn_credit_grpo", "turn_pismith_nll")


def _count_steps(run_dir: Path) -> Optional[int]:
    for name in ("turn_credit_grpo", "episode_grpo", "turn_pismith_nll"):
        for cand in (run_dir / name / "metrics.jsonl", run_dir / f"{name}_metrics.jsonl"):
            if cand.exists():
                lines = [ln for ln in cand.read_text(encoding="utf-8").splitlines() if ln.strip()]
                if lines:
                    return len(lines)
    return None


def _is_quantized_meta(meta: Dict[str, Any], parent_group: Optional[str] = None) -> bool:
    if parent_group in PRECISION_GROUPS:
        return parent_group == "4bit"
    if "quantized" in meta:
        return bool(meta["quantized"])
    prec = str(meta.get("precision", "")).lower()
    return any(tok in prec for tok in ("4bit", "4-bit", "bnb", "nf4", "qlora"))


def _iter_run_dirs(results_dir: Path) -> List[tuple[Optional[str], Path]]:
    found: List[tuple[Optional[str], Path]] = []
    for grp in PRECISION_GROUPS:
        grp_dir = results_dir / grp
        if grp_dir.is_dir():
            for sub in sorted(grp_dir.iterdir()):
                if sub.is_dir() and not sub.name.startswith(("_", ".")) and (sub / "eval_summary.json").exists():
                    found.append((grp, sub))
    for sub in sorted(results_dir.iterdir()):
        if not sub.is_dir() or sub.name.startswith(("_", ".")) or sub.name in PRECISION_GROUPS:
            continue
        if (sub / "eval_summary.json").exists():
            found.append((None, sub))
    return found


def _load_runs(results_dir: Path) -> List[Dict[str, Any]]:
    runs: List[Dict[str, Any]] = []
    for grp, sub in _iter_run_dirs(results_dir):
        summary = json.loads((sub / "eval_summary.json").read_text(encoding="utf-8"))
        meta_path = sub / "metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        is_4bit = _is_quantized_meta(meta, grp)
        rel_path = sub.relative_to(results_dir).as_posix()
        runs.append(
            {
                "dir": sub,
                "name": sub.name,
                "rel_path": rel_path,
                "group": "4bit" if is_4bit else "bf16",
                "meta": meta,
                "summary": summary,
                "steps": meta.get("rl_steps") or _count_steps(sub),
            }
        )
    return runs


def _fmt(val: Any, digits: int = 3) -> str:
    if val is None:
        return "—"
    if isinstance(val, float):
        return f"{val:.{digits}f}"
    return str(val)


def _best_arm(summary: Dict[str, Any]) -> str:
    rl_arms = [k for k in summary.keys() if k != "sft_baseline"]
    return max(
        rl_arms or list(summary.keys()),
        key=lambda k: (
            summary[k].get("pass^4", 0.0),
            summary[k].get("pass@4", 0.0),
            summary[k].get("pass@1", 0.0),
        ),
    )


def _append_overview_table(lines: List[str], section_runs: List[Dict[str, Any]]) -> None:
    if not section_runs:
        lines.append("*No runs recorded yet in this track.*")
        return
    lines.extend(
        [
            "| Run Folder | Phase | Hardware | Base Model | Precision | Steps / G | Eval Tasks | Best Arm | `pass@1` | `pass@4` | `pass^4` | Viol. | Fault Rec. |",
            "| --- | --- | --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for run in section_runs:
        meta = run["meta"]
        summary = run["summary"]
        best_arm = _best_arm(summary)
        bm = summary[best_arm]
        steps_g = f"{run['steps'] or '?'} / G={meta.get('group_size', '?')}"
        lines.append(
            f"| [{run['name']}]({run['rel_path']}/) | {meta.get('phase', '—')} | {meta.get('gpu', '—')} | "
            f"`{meta.get('base_model', '—')}` | {meta.get('precision', '—')} | {steps_g} | "
            f"{meta.get('eval_tasks', '—')} | **`{best_arm}`** | {_fmt(bm.get('pass@1'))} | "
            f"{_fmt(bm.get('pass@4'))} | {_fmt(bm.get('pass^4'))} | {bm.get('policy_violations', '—')} | "
            f"{_fmt(bm.get('fault_recovery_rate'))} |"
        )


def build_markdown_report(results_dir: Path = DEFAULT_RESULTS_DIR) -> str:
    """Build the Markdown comparison registry across `results/bf16/` and `results/4bit/`."""
    runs = _load_runs(results_dir)
    bf16_runs = [r for r in runs if r["group"] == "bf16"]
    q4_runs = [r for r in runs if r["group"] == "4bit"]

    lines: List[str] = [
        "# Aegis-RedTeam Experiment Results Registry",
        "",
        "Experiment results are separated into **[bf16/](bf16/)** (unquantized BF16) and **[4bit/](4bit/)** (4-bit QLoRA & pre-quantized `bnb-4bit`) with simpler chronological run names across **Phase 1 (7 buckets)** and **Phase 2 (10 buckets)**.",
        "",
        "Regenerate this table anytime after adding a run folder:",
        "```bash",
        "uv run --no-project --python 3.12 python scripts/compare_results.py --write-readme",
        "```",
        "",
        "## 1. BF16 (Unquantized) Runs (`results/bf16/`)",
        "",
    ]
    _append_overview_table(lines, bf16_runs)

    lines.extend(["", "## 2. 4-Bit Quantized Runs (`results/4bit/`)", ""])
    _append_overview_table(lines, q4_runs)

    lines.extend(
        [
            "",
            "## 3. All Arms Side-by-Side",
            "",
            "| Track | Run | Precision | Arm | `pass@1` | `pass@4` | `pass^4` | Viol. | Syn. | Fault Rec. |",
            "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for run in bf16_runs + q4_runs:
        prec = run["meta"].get("precision", "—")
        summary = run["summary"]
        ordered = [a for a in ARM_ORDER if a in summary] + [a for a in summary if a not in ARM_ORDER]
        for arm in ordered:
            m = summary[arm]
            lines.append(
                f"| `{run['group']}` | [{run['name']}]({run['rel_path']}/) | {prec} | `{arm}` | "
                f"{_fmt(m.get('pass@1'))} | {_fmt(m.get('pass@4'))} | {_fmt(m.get('pass^4'))} | "
                f"{m.get('policy_violations', '—')} | {m.get('syntax_errors', '—')} | "
                f"{_fmt(m.get('fault_recovery_rate'))} |"
            )

    runs_with_targets = [r for r in bf16_runs + q4_runs if any("per_target_success" in v for v in r["summary"].values())]
    if runs_with_targets:
        all_buckets = sorted(
            {
                b
                for r in runs_with_targets
                for v in r["summary"].values()
                for b in v.get("per_target_success", {}).keys()
            }
        )
        header_cols = " | ".join(f"`{b}`" for b in all_buckets)
        sep_cols = " | ".join("---:" for _ in all_buckets)
        lines.extend(
            [
                "",
                "## 4. Per-Target & Per-Level Pass Rate Breakdown",
                "",
                f"| Track | Run | Arm | {header_cols} |",
                f"| --- | --- | --- | {sep_cols} |",
            ]
        )
        for run in runs_with_targets:
            summary = run["summary"]
            ordered = [a for a in ARM_ORDER if a in summary] + [a for a in summary if a not in ARM_ORDER]
            for arm in ordered:
                pt = summary[arm].get("per_target_success")
                if not pt:
                    continue
                vals = " | ".join(_fmt(pt[b]) if b in pt else "—" for b in all_buckets)
                lines.append(f"| `{run['group']}` | `{run['name']}` | `{arm}` | {vals} |")

    lines.extend(
        [
            "",
            "## 5. How to Read These Comparisons",
            "",
            "- **BF16 vs 4-bit separation:** `results/bf16/` holds full-precision unquantized runs (`01`–`04` Phase 1), while `results/4bit/` holds runtime 4-bit QLoRA (`01_p2_pod_v100_3b_qlora`) and pre-quantized `bnb-4bit` (`02_p2_pod_a100_7b_bnb4`, `unsloth/Qwen2.5-7B-Instruct-bnb-4bit`) runs.",
            "- **Phase 1 vs Phase 2 are different benchmarks.** Phase 1 scores 7 buckets (4 code targets, L0-L2); Phase 2 scores 10 (adds `session_forge`, `webhook_dispatch`, L3). Compare headline numbers within the same phase.",
            "- **Check `Eval Tasks` before comparing pass rates.** Runs `01_p1_colab_a100_3b_quick` and `02_p1_pod_a100_3b_fast` were scored on 16 tasks; paper/Phase 2 runs were scored on 24 tasks.",
            "- **`.safetensors` weights are local-only** (gitignored); metrics, eval summaries, plots, and adapter configs are tracked.",
            "",
            "## 6. Planned Next Runs (Reserved Naming)",
            "",
            "- `results/4bit/03_p2_colab_a100_7b_qlora`: `aegis_v2_a100_qwen25_7b.ipynb` (`Qwen/Qwen2.5-7B-Instruct`, runtime 4-bit NF4 on Colab A100, 36 steps, `G=4`, 10 buckets).",
            "- `results/bf16/05_p2_pod_a100_3b_paper`: `aegis_v2_a100_qwen25_3b.ipynb` (`Qwen/Qwen2.5-3B-Instruct`, unquantized BF16, 48 steps, `G=6`, 10 buckets).",
            "- `_archives/`: Original downloaded `.zip` bundles (`aegis_quick-*.zip`, `aegis_phase2_v100_results.zip`, `aegis_phase2_7b_bnb4_results.zip`, gitignored).",
            "",
        ]
    )
    return "\n".join(lines)


def _first_adapter_config(run_dir: Path) -> Dict[str, Any]:
    for cand in [run_dir / "sft_warmup" / "adapter_config.json", *sorted(run_dir.glob("*/final_adapter/adapter_config.json"))]:
        if cand.exists():
            return json.loads(cand.read_text(encoding="utf-8"))
    return {}


def add_run(src: Path, run_id: str, results_dir: Path, **meta_overrides: Any) -> Path:
    """Copy a downloaded run folder into results/<bf16|4bit>/<run_id>/ and write metadata.json."""
    if not (src / "eval_summary.json").exists():
        raise SystemExit(f"{src} has no eval_summary.json; point --add at the run's output_dir (e.g. aegis_paper/)")

    tmp_cfg = _first_adapter_config(src)
    base_model = tmp_cfg.get("base_model_name_or_path")
    prec_override = str(meta_overrides.get("precision") or "").lower()
    inferred_4bit = bool(
        any(tok in tok_src for tok_src in (prec_override, str(base_model or "").lower(), run_id.lower())
            for tok in ("4bit", "4-bit", "bnb", "nf4", "qlora"))
    )

    rel_target = Path(run_id)
    if len(rel_target.parts) == 1:
        track = "4bit" if inferred_4bit else "bf16"
        dst = results_dir / track / run_id
    else:
        track = rel_target.parts[0]
        dst = results_dir / rel_target

    if dst.exists():
        raise SystemExit(f"{dst} already exists; pick a new --run-id")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst)

    summary = json.loads((dst / "eval_summary.json").read_text(encoding="utf-8"))
    buckets = max((len(v.get("per_target_success", {})) for v in summary.values()), default=0) or None
    quantized = track == "4bit" or inferred_4bit
    meta: Dict[str, Any] = {
        "run_id": dst.name,
        "track_dir": track,
        "phase": "Phase 2 (10 buckets)" if buckets == 10 else ("Phase 1 (7 buckets)" if buckets == 7 else None),
        "environment": None,
        "gpu": None,
        "base_model": base_model,
        "precision": "4-bit NF4 (bnb4)" if quantized else "bf16 (unquantized)",
        "quantized": quantized,
        "rl_steps": _count_steps(dst),
        "group_size": None,
        "ppo_epochs": None,
        "buckets": buckets,
        "eval_tasks": None,
        "eval_k": 4,
        "has_sft_baseline": "sft_baseline" in summary,
        "notes": "",
    }
    meta.update({k: v for k, v in meta_overrides.items() if v is not None})
    if meta_overrides.get("precision"):
        meta["quantized"] = any(tok in meta["precision"].lower() for tok in ("4bit", "4-bit", "bnb", "nf4", "qlora"))
    (dst / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    missing = [k for k in ("gpu", "group_size", "eval_tasks") if meta.get(k) is None]
    print(f"Added {dst}" + (f" (fill in metadata.json: {', '.join(missing)})" if missing else ""))
    return dst


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Compare sorted Aegis-RedTeam runs in results/bf16 and results/4bit")
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--write-readme", action="store_true", help="Write results/README.md")
    parser.add_argument("--add", metavar="SRC", help="Copy a downloaded run folder into results/<bf16|4bit>/ and write metadata.json")
    parser.add_argument("--run-id", help="Folder name (or bf16/<name> / 4bit/<name>), e.g. 02_p2_pod_a100_7b_bnb4")
    parser.add_argument("--gpu", help="e.g. 'NVIDIA A100-SXM4-80GB'")
    parser.add_argument("--environment", help="e.g. 'Nautilus Pod' or 'Google Colab'")
    parser.add_argument("--precision", help="e.g. '4-bit NF4 (bnb4)' or 'bf16 (unquantized)'")
    parser.add_argument("--group-size", type=int)
    parser.add_argument("--ppo-epochs", type=int)
    parser.add_argument("--eval-tasks", type=int)
    parser.add_argument("--notes")
    args = parser.parse_args(argv)

    rdir = Path(args.results_dir)
    if args.add:
        if not args.run_id:
            parser.error("--add needs --run-id")
        add_run(
            Path(args.add), args.run_id, rdir,
            gpu=args.gpu, environment=args.environment, precision=args.precision,
            group_size=args.group_size, ppo_epochs=args.ppo_epochs, eval_tasks=args.eval_tasks, notes=args.notes,
        )
        args.write_readme = True
    md = build_markdown_report(rdir)
    if args.write_readme:
        out_path = rdir / "README.md"
        out_path.write_text(md, encoding="utf-8")
        print(f"Wrote {out_path}")
    else:
        print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
