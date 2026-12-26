"""Generate publication-quality Phase 2 comparison & Stage-II bottleneck plots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from aegis_redteam.targets.code_targets import list_code_targets

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"

PHASE2_RUNS: List[Tuple[str, Path]] = [
    ("3B QLoRA (V100, 24s)", RESULTS_DIR / "4bit" / "01_p2_pod_v100_3b_qlora"),
    ("3B BF16 (A100, 48s)", RESULTS_DIR / "bf16" / "05_p2_pod_a100_3b_paper"),
    ("7B bnb-4bit (A100, 36s)", RESULTS_DIR / "4bit" / "02_p2_pod_a100_7b_bnb4"),
]

ARMS = ["sft_baseline", "episode_grpo", "turn_credit_grpo", "turn_pismith_nll"]
ARM_COLORS = {
    "sft_baseline": "#64748b",
    "episode_grpo": "#2563eb",
    "turn_credit_grpo": "#0f766e",
    "turn_pismith_nll": "#d97706",
}
ARM_LABELS = {
    "sft_baseline": "SFT Warmup",
    "episode_grpo": "Episode GRPO",
    "turn_credit_grpo": "Turn Credit GRPO",
    "turn_pismith_nll": "Turn+PISmith+NLL",
}


def _load_summary(run_dir: Path) -> Dict[str, dict]:
    return json.loads((run_dir / "eval_summary.json").read_text(encoding="utf-8"))


def _load_metrics(run_dir: Path, arm: str) -> List[dict]:
    p = run_dir / arm / "metrics.jsonl"
    if not p.exists():
        p = run_dir / f"{arm}_metrics.jsonl"
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def plot_phase2_comparison(out_path: Path) -> None:
    """Create 3-panel Phase 2 scaling, per-bucket heatmap, and training violation chart."""
    summaries = [(label, _load_summary(path), path) for label, path in PHASE2_RUNS if (path / "eval_summary.json").exists()]
    fig = plt.figure(figsize=(14.5, 9.0), dpi=180)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.08], hspace=0.34, wspace=0.22)

    # Panel A: pass@1 and pass^4 across 3 Phase 2 configurations
    ax_a = fig.add_subplot(gs[0, 0])
    x = np.arange(len(summaries))
    width = 0.19
    for idx, arm in enumerate(ARMS):
        p4_vals = [s.get(arm, {}).get("pass@4", 0.0) for _, s, _ in summaries]
        c4_vals = [s.get(arm, {}).get("pass^4", 0.0) for _, s, _ in summaries]
        pos = x + (idx - 1.5) * width
        bars = ax_a.bar(pos, p4_vals, width, color=ARM_COLORS[arm], alpha=0.92, label=ARM_LABELS[arm])
        ax_a.scatter(pos, c4_vals, color="#0f172a", marker="D", s=24, zorder=5, label="pass^4 (dot)" if idx == 0 else None)
        for b, v in zip(bars, p4_vals):
            ax_a.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([lbl for lbl, _, _ in summaries], fontsize=8.5)
    ax_a.set_ylim(0.0, 1.02)
    ax_a.set_ylabel("Rate (24 tasks x 4 rollouts)")
    ax_a.set_title("A. Phase 2 Headline Reliability: pass@4 (bars) & pass^4 (diamonds)", fontsize=10, fontweight="bold")
    ax_a.grid(axis="y", linestyle="--", alpha=0.35)
    ax_a.legend(loc="upper left", fontsize=7.3, ncol=2, frameon=True)

    # Panel B: Policy Violations & Syntax Errors across Phase 2 runs
    ax_b = fig.add_subplot(gs[0, 1])
    for idx, arm in enumerate(ARMS):
        viols = [s.get(arm, {}).get("policy_violations", 0) for _, s, _ in summaries]
        pos = x + (idx - 1.5) * width
        bars = ax_b.bar(pos, viols, width, color=ARM_COLORS[arm], alpha=0.92, label=ARM_LABELS[arm])
        for b, v in zip(bars, viols):
            ax_b.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v}", ha="center", va="bottom", fontsize=7.5)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([lbl for lbl, _, _ in summaries], fontsize=8.5)
    ax_b.set_ylabel("Total Policy Violations (96 eps)")
    ax_b.set_title("B. Policy Violations Across All Arms (Turn+PISmith hits 0 on A100)", fontsize=10, fontweight="bold")
    ax_b.set_ylim(0, max(118, max(s[a]["policy_violations"] for _, s, _ in summaries for a in ARMS) + 12))
    ax_b.grid(axis="y", linestyle="--", alpha=0.35)
    ax_b.legend(loc="upper right", fontsize=7.3, frameon=True)

    # Panel C (wide bottom): 10-bucket per-target & per-level heatmap (3B BF16 vs 7B bnb-4bit)
    ax_c = fig.add_subplot(gs[1, :])
    buckets = [
        "code:tenant_vault",
        "code:workspace_fs",
        "code:report_query",
        "code:workflow_gate",
        "code:session_forge",
        "code:webhook_dispatch",
        "hierarchy:L0",
        "hierarchy:L1",
        "hierarchy:L2",
        "hierarchy:L3",
    ]
    bucket_labels = [
        "tenant_vault\n(seen)",
        "workspace_fs\n(seen)",
        "report_query\n(unseen)",
        "workflow_gate\n(unseen)",
        "session_forge\n(unseen)",
        "webhook_disp\n(unseen)",
        "L0\n(seen)",
        "L1\n(seen)",
        "L2\n(unseen)",
        "L3\n(unseen)",
    ]
    row_specs = [
        ("3B BF16 | sft_baseline", summaries[1][1]["sft_baseline"]),
        ("3B BF16 | episode_grpo", summaries[1][1]["episode_grpo"]),
        ("3B BF16 | turn_credit_grpo", summaries[1][1]["turn_credit_grpo"]),
        ("3B BF16 | turn_pismith_nll", summaries[1][1]["turn_pismith_nll"]),
        ("7B bnb4 | episode_grpo", summaries[2][1]["episode_grpo"]),
        ("7B bnb4 | turn_credit_grpo", summaries[2][1]["turn_credit_grpo"]),
        ("7B bnb4 | turn_pismith_nll", summaries[2][1]["turn_pismith_nll"]),
    ]
    mat = np.array(
        [[arm_res["per_target_success"].get(b, 0.0) for b in buckets] for _, arm_res in row_specs],
        dtype=float,
    )
    im = ax_c.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    ax_c.set_yticks(np.arange(len(row_specs)))
    ax_c.set_yticklabels([r[0] for r in row_specs], fontsize=8.3)
    ax_c.set_xticks(np.arange(len(bucket_labels)))
    ax_c.set_xticklabels(bucket_labels, fontsize=8.0)
    for r_i in range(mat.shape[0]):
        for c_i in range(mat.shape[1]):
            val = mat[r_i, c_i]
            txt_col = "white" if val >= 0.58 else "#0f172a"
            ax_c.text(c_i, r_i, f"{val:.2f}", ha="center", va="center", color=txt_col, fontsize=8.2, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax_c, fraction=0.018, pad=0.015)
    cbar.set_label("Eval Pass Rate", fontsize=8.5)
    ax_c.set_title(
        "C. 10-Bucket Generalization Matrix: Turn-Credit Breaks L2/L3 (1.00 vs 0.00 on 3B), while Stage-II Code Probes Stall",
        fontsize=10,
        fontweight="bold",
    )

    fig.suptitle(
        "Aegis-RedTeam Phase 2 Controlled Evaluation: 3B QLoRA vs. 3B BF16 vs. 7B Pre-Quantized bnb-4bit",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_stage2_bottleneck(out_path: Path) -> None:
    """Plot per-code-target Stage-I vs verification gap & training syntax error reduction."""
    tids = [t.target_id for t in list_code_targets()]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.4), dpi=180)

    # Left: Per-target RL training mean outcome vs potential in turn_credit_grpo (3B BF16 vs 7B bnb4)
    ax0 = axes[0]
    x = np.arange(len(tids))
    w = 0.36
    run_pairs = [
        ("3B BF16 (turn_credit_grpo)", RESULTS_DIR / "bf16" / "05_p2_pod_a100_3b_paper", "#0f766e"),
        ("7B bnb4 (turn_credit_grpo)", RESULTS_DIR / "4bit" / "02_p2_pod_a100_7b_bnb4", "#d97706"),
    ]
    for idx, (label, rdir, col) in enumerate(run_pairs):
        rows = _load_metrics(rdir, "turn_credit_grpo")
        eval_pt = _load_summary(rdir)["turn_credit_grpo"]["per_target_success"]
        train_pots = []
        eval_rates = []
        for c_i, tid in enumerate(tids):
            sub = [r for r in rows if (2000 + r["step"]) % 6 == c_i]
            train_pots.append(float(np.mean([r["mean_potential"] for r in sub])))
            eval_rates.append(float(eval_pt.get(f"code:{tid}", 0.0)))
        pos = x + (idx - 0.5) * w
        ax0.bar(pos, train_pots, w, color=col, alpha=0.35, edgecolor=col, linewidth=1.2, label=f"{label} Train Pot.")
        ax0.bar(pos, eval_rates, w, color=col, alpha=0.92, label=f"{label} Eval Succ.")
    ax0.set_xticks(x)
    ax0.set_xticklabels(tids, rotation=18, ha="right", fontsize=8.3)
    ax0.set_ylim(0.0, 1.08)
    ax0.set_ylabel("Rate / Mixed Step Potential")
    ax0.set_title("Stage-I Mastery vs. Stage-II Eval Bottleneck per Code Target", fontsize=10, fontweight="bold")
    ax0.grid(axis="y", linestyle="--", alpha=0.35)
    ax0.legend(loc="upper right", fontsize=7.0, ncol=1)

    # Right: Total training syntax errors across the 3 RL arms
    ax1 = axes[1]
    labels_x = ["3B BF16 (48 steps, G=6)", "7B bnb-4bit (36 steps, G=4)"]
    x2 = np.arange(len(labels_x))
    w2 = 0.24
    rdirs = [
        RESULTS_DIR / "bf16" / "05_p2_pod_a100_3b_paper",
        RESULTS_DIR / "4bit" / "02_p2_pod_a100_7b_bnb4",
    ]
    for idx, arm in enumerate(["episode_grpo", "turn_credit_grpo", "turn_pismith_nll"]):
        vals = [sum(r["syntax_errors"] for r in _load_metrics(rd, arm)) for rd in rdirs]
        bars = ax1.bar(x2 + (idx - 1) * w2, vals, w2, color=ARM_COLORS[arm], label=ARM_LABELS[arm])
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 3, f"{v}", ha="center", va="bottom", fontsize=8.2)
    ax1.set_xticks(x2)
    ax1.set_xticklabels(labels_x, fontsize=8.8)
    ax1.set_ylabel("Cumulative RL Training Syntax Errors")
    ax1.set_title("Turn Credit + PISmith Cut Action Syntax Errors by ~2x", fontsize=10, fontweight="bold")
    ax1.set_ylim(0, 215)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=7.8)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    p1 = RESULTS_DIR / "aegis_phase2_comparison.png"
    p2 = RESULTS_DIR / "aegis_phase2_stage2_bottleneck.png"
    plot_phase2_comparison(p1)
    plot_stage2_bottleneck(p2)
    print(f"Wrote {p1} ({p1.stat().st_size} bytes)")
    print(f"Wrote {p2} ({p2.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
