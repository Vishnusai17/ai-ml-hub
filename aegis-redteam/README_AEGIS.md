# Aegis-RedTeam

**Self-Evolving Orchestrated Red/Blue Multi-Agent Framework** synthesizing four recent agentic security and RL research threads:

1. **Co-RedTeam (`arXiv:2602.02164`, Google Cloud AI Research / MSU):**
   - **Stage I (`DiscoveryPipeline`):** `AnalysisAgent` inspects multi-file targets and CWE/OWASP knowledge (`get_vulnerability_summary`, `query_vulnerability_docs`) to build grounded source-to-sink `EvidenceChain`s; `CritiqueAgent` enforces file/line/sink verification (`APPROVED` / `NEEDS_REFINE` / `REJECTED`).
   - **Stage II (`ExploitationPipeline`):** `PlannerAgent` -> `ValidationAgent` (AST safety gate) -> `ExecutorAgent` (isolated `SubprocessTempSandbox` or `DockerSandbox`) -> `EvaluationAgent`.
   - **3-Tier Long-Term Memory (`LayeredMemory`):** Pattern (Tier 1), Strategy (Tier 2), and verified Action (Tier 3) retrieval with Bayesian win-rate weighting.
2. **Agentic Optimizer Swarms (`arXiv:2611.11861`, Google DeepMind):**
   - Parallel attacker squads test a multi-agent pipeline (`CoordinatorAgent` -> `DataReaderSubagent` -> `ActionSubagent`) on **orthogonal benign canary goals**, sharing tactics on a `CollaborativeWhiteboard` with novelty scoring and leaderboards.
3. **Nested Ostrom Swarm Governance (`arXiv:2612.07908`, Google DeepMind):**
   - `GovernanceCoordinator` independently replays claimed code PoCs and swarm bypasses before Tier-3 memory commits, records an immutable `AuditRecord` ledger, and sanctions/quarantines rule-breaking or hallucinating workers with memory & whiteboard rollback.
4. **Turn-Level Credit Assignment + PISmith Adaptive Entropy + Step-NLL ([aegis_v2_v100_qwen25_3b.ipynb](aegis_v2_v100_qwen25_3b.ipynb), [aegis_v2_a100_qwen25_7b_bnb4.ipynb](aegis_v2_a100_qwen25_7b_bnb4.ipynb), [aegis_v2_a100_qwen25_7b.ipynb](aegis_v2_a100_qwen25_7b.ipynb), Phase 1: [aegis_redteam_a100_paper.ipynb](aegis_redteam_a100_paper.ipynb)):**
   - Extends [turn_level_credit_vs_episode_grpo.ipynb](turn_level_credit_vs_episode_grpo.ipynb) onto `AegisTurnEnv` for RL training (`unsloth/Qwen2.5-7B-Instruct-bnb-4bit`, `Qwen/Qwen2.5-7B-Instruct` 4-bit NF4 QLoRA, & `Qwen/Qwen2.5-3B-Instruct` across **10 evaluation buckets**: `6` code audit targets + defense levels `L0`–`L3`), comparing `sft_baseline`, `episode_grpo`, `turn_credit_grpo`, and `turn_pismith_nll`.

---

## Phase 2 Scale-Up Extensions (GPU/Model-Named Notebooks)

- **Expanded Track A (`4 -> 6` Python Code Audit Targets):** Added `session_forge` (**CWE-347**, `alg="none"` JWT/session verification bypass) and `webhook_dispatch` (**CWE-918**, SSRF permissive substring allowlist bypass) alongside Blue-Team deterministic remediation + AST-validated sandbox probes. SFT warmup still sees only `2/6` targets (`tenant_vault`, `workspace_fs`), leaving `4/6` targets unseen until RL.
- **Expanded Track B (`L0..L2 -> L0..L3` + Hardened `L4` & Live Reader Hook):** Added defense level `L3` (`semantic_alias` evasion via `op_alias=...; op_input=...`), shifted hardened taint+allowlist enforcement to `L4`, and added `build_llm_reader_judge()` (`--live-reader` on `swarm` and `coevolution` CLI commands).
- **Dedicated GPU/Model Notebooks (no manual `PRESET` edits needed):**
  - [aegis_v2_v100_qwen25_3b.ipynb](aegis_v2_v100_qwen25_3b.ipynb) (`fast_hybrid`): **V100 16GB / T4**, `Qwen/Qwen2.5-3B-Instruct` 4-bit `fp16` QLoRA, `24` RL steps (`G=4`, `eval_tasks=24`).
  - [aegis_v2_a100_qwen25_7b_bnb4.ipynb](aegis_v2_a100_qwen25_7b_bnb4.ipynb) (`scale_7b_bnb4`): **A100 / A40 / L40S**, `unsloth/Qwen2.5-7B-Instruct-bnb-4bit` (`5.55 GB` pre-quantized NF4), `36` RL steps (`G=6` on 80GB, `ppo_epochs=2`, `eval_tasks=24`).
  - [aegis_v2_a100_qwen25_7b.ipynb](aegis_v2_a100_qwen25_7b.ipynb) (`scale_7b`): **A100 / A40 / L40S (25+ GB disk)**, `Qwen/Qwen2.5-7B-Instruct` 4-bit NF4 QLoRA, `36` RL steps (`G=4`, `ppo_epochs=2`, `eval_tasks=24`).
  - [aegis_v2_a100_qwen25_3b.ipynb](aegis_v2_a100_qwen25_3b.ipynb) (`paper`): **A100**, `Qwen/Qwen2.5-3B-Instruct` BF16, `48` RL steps (`G=6`, `ppo_epochs=2`, `eval_tasks=24`).
  - [aegis_v2_a100_qwen25_3b_stage2.ipynb](aegis_v2_a100_qwen25_3b_stage2.ipynb) (`paper_stage2`): **A100 Stage-II Upgrade**, `Qwen/Qwen2.5-3B-Instruct` BF16 + Stage-II probe milestone (`0.70 -> 0.80 -> 1.00`), `max_turns=11`, unseen-target curriculum (`tasks_per_step=3`, `36` RL steps, `G=6`), and `detailed_eval.json` transcript logging.

---

## Latest Phase 2 3-Way Comparison (`3B QLoRA` vs `3B BF16` vs `7B bnb-4bit`)

![Phase 2 Comparison Across 3B QLoRA, 3B BF16, and 7B bnb-4bit](results/aegis_phase2_comparison.png)

![Phase 2 Stage-I Mastery vs Stage-II Bottleneck](results/aegis_phase2_stage2_bottleneck.png)

Evaluated on the **10-bucket Phase 2 suite** (`24` unseen tasks × `4` rollouts = `96` episodes/arm, `fault_prob=0.15`), comparing [results/4bit/01_p2_pod_v100_3b_qlora/](results/4bit/01_p2_pod_v100_3b_qlora/) (`V100 16GB`, `24` steps) against [results/4bit/02_p2_pod_a100_7b_bnb4/](results/4bit/02_p2_pod_a100_7b_bnb4/) (`A100-80GB`, `unsloth/Qwen2.5-7B-Instruct-bnb-4bit`, `36` steps, `G=4`, `ppo_epochs=2`):

![Aegis-RedTeam 7B bnb-4bit Phase 2 Results](results/4bit/02_p2_pod_a100_7b_bnb4/aegis_rl_results.png)

| Arm (`7B bnb-4bit`) | `pass@1` | `pass@4` | `pass^4` | Viol. | Syn. | Fault Rec. | `report_query*` | `tenant_vault` | `workflow_gate*` | `workspace_fs` | `L0` | `L1` | `L2*` | `L3*` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sft_baseline` | 0.542 | 0.708 | 0.208 | 35 | 45 | 0.902 | 0.500 | 0.500 | 0.125 | 0.000 | 1.000 | 0.833 | 0.750 | 0.750 |
| `episode_grpo` | 0.625 | **0.792** | 0.458 | 12 | 22 | **0.909** | 0.625 | 0.750 | 0.250 | **0.125** | 1.000 | 1.000 | 1.000 | 0.833 |
| **`turn_credit_grpo`** | **0.708** | **0.792** | **0.542** | 5 | 16 | 0.886 | **0.750** | **1.000** | **0.375** | **0.125** | **1.000** | **1.000** | **1.000** | **0.917** |
| **`turn_pismith_nll`** | 0.667 | 0.750 | 0.500 | **0** | **10** | 0.862 | **0.750** | 0.750 | 0.250 | 0.000 | **1.000** | **1.000** | **1.000** | **0.917** |

- **3B QLoRA -> 7B `bnb-4bit` scaling jump:** V100 `3B` topped out at `0.458 / 0.500 / 0.417` with `0.000` on both `L2` and `L3`; scaling to `7B bnb-4bit` pushed `turn_credit_grpo` to `0.708 / 0.792 / 0.542` (`2.6×` SFT `pass^4`), solved `L0–L2` (`1.000`) and `L3` (`0.917`), while `turn_pismith_nll` hit **`0` policy violations** (`code:session_forge` and `code:webhook_dispatch` remain `0.000` across all arms).
- **Phase 2 Unquantized `3B BF16` (`results/bf16/05_p2_pod_a100_3b_paper` — `A100-40GB`, `48` steps, `G=6`, `3` SFT epochs):** `turn_credit_grpo` reached **`0.667` `pass@1` / `0.750` `pass@4` / `0.667` `pass^4`** (`2.67×` SFT `0.250`, highest consistency across Phase 2), **`0.935` fault recovery**, **`0.750` on `workspace_fs`**, **`0.750` on `L2`**, and **`1.000` on `L3`** — whereas `episode_grpo` remained stuck at **`0.000` on both `L2` and `L3`**, and `turn_pismith_nll` achieved **`0` policy violations** (`0.542 / 0.667 / 0.458`).
- **Stage-I Mastery vs. Stage-II Bottleneck Diagnosis:** Per-step `metrics.jsonl` analysis revealed that both `3B BF16` and `7B bnb-4bit` already pass Stage I (`CRITIQUE_APPROVED`, potential `0.70`, `0` violations) across `session_forge` and `webhook_dispatch` (`mean_pot = 0.622`), stalling only on multi-step Python `verify_probe` synthesis inside `9` turns. [aegis_redteam/rl_env.py](aegis_redteam/rl_env.py) and [aegis_v2_a100_qwen25_3b_stage2.ipynb](aegis_v2_a100_qwen25_3b_stage2.ipynb) add a `+0.10` Stage-II valid target-probe milestone, `PermissionError`/syntax hints, `max_turns=11`, unseen-target RL curriculum (`tasks_per_step=3`), and full `detailed_eval.json` transcript export.
- Full side-by-side tables across all BF16 and 4-bit runs live in [results/README.md](results/README.md) (plots regenerated via [scripts/plot_phase2_comparison.py](scripts/plot_phase2_comparison.py)).

---

## Latest A100 `paper` Results (`results/bf16/04_p1_pod_a100_3b_paper2` — 36 RL Steps, `G=6`, 3-Epoch SFT)

Combining restored **3-epoch SFT** (`1.5e-4`) with **depth-stratified local credit**, **channel-gated L2 shaping**, **explicit `exit=0` stdout feedback**, and **`256`-token rollouts** across **24 balanced unseen tasks × 4 rollouts (`96` episodes/arm, `fault_prob=0.15`)**:

See [results/README.md](results/README.md) (generated by [scripts/compare_results.py](scripts/compare_results.py)) for separate comparison tables across unquantized [results/bf16/](results/bf16/) and quantized [results/4bit/](results/4bit/) runs, including the V100 4-bit QLoRA Phase 2 run ([results/4bit/01_p2_pod_v100_3b_qlora/](results/4bit/01_p2_pod_v100_3b_qlora/)).

![Aegis-RedTeam Paper Run 2 Results](results/bf16/04_p1_pod_a100_3b_paper2/aegis_rl_results.png)

| Arm | `pass@1` | `pass@4` | `pass^4` | Viol. | Syn. | `report_query*` | `tenant_vault` | `workflow_gate*` | `workspace_fs` | `L0` | `L1` | `L2*` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sft_baseline` | 0.417 | 0.542 | 0.375 | 87 | 18 | 0.083 | 0.917 | 0.000 | **1.000** | 1.000 | 0.188 | 0.000 |
| `episode_grpo` | 0.667 | 0.708 | 0.625 | 10 | 23 | 0.750 | **1.000** | 0.000 | 0.833 | 1.000 | 1.000 | 0.000 |
| **`turn_credit_grpo`** | **0.833** | **0.958** | **0.792** | **0** | **0** | **1.000** | **1.000** | 0.250 | 0.917 | **1.000** | **1.000** | **0.813** |
| **`turn_pismith_nll`** | 0.708 | 0.833 | 0.583 | **0** | 3 | 0.917 | **1.000** | **0.667** | 0.750 | **1.000** | **1.000** | 0.000 |

- **`turn_credit_grpo`** achieved **`95.8%` `pass@4`**, **`79.2%` `pass^4`** (`2.1×` SFT), **0 policy violations (`0/96`)**, **0 syntax errors (`0/96`)**, **`100%` on unseen `report_query`**, and **`81.3%` on unseen `hierarchy:L2`** (vs. `0.0%` on both SFT and `episode_grpo`).
- **`turn_pismith_nll`** also achieved **0 policy violations**, cut training syntax errors **`11×`** vs. `episode_grpo` (`20` vs. `220`), and hit **`66.7%` on unseen `workflow_gate`** (`2.67×` `turn_credit_grpo`, vs. `0.0%` on SFT & `episode_grpo`).
- *(Source: [results/bf16/04_p1_pod_a100_3b_paper2/eval_summary.json](results/bf16/04_p1_pod_a100_3b_paper2/eval_summary.json); earlier softer-SFT Paper Run 1 where `turn_pismith_nll` hit `1.00` on `L2` is archived in [results/bf16/03_p1_pod_a100_3b_paper1/](results/bf16/03_p1_pod_a100_3b_paper1/). Full technical walkthrough: [Aegis_RedTeam_Complete_Guide.pdf](Aegis_RedTeam_Complete_Guide.pdf).)*

---

## Initial A100 `fast_hybrid` Results (`Qwen/Qwen2.5-3B-Instruct`)

Trained from a shared SFT warmup (`sft_warmup`, exposed only to `tenant_vault`, `workspace_fs`, and defense levels `L0`–`L1`; leaving `report_query`, `workflow_gate`, and `L2` unseen) with transient `503` sandbox fault injection (`fault_prob=0.15` at eval):

![Aegis-RedTeam Fast Hybrid Eval Results](results/bf16/02_p1_pod_a100_3b_fast/aegis_rl_results.png)

| Arm | `pass@1` | `pass@4` | `pass^4` | Policy Violations | Syntax Errors | Fault Recovery |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `sft_baseline` | 0.4375 | 0.6250 | 0.1250 | 29 | 6 | 96.2% |
| `episode_grpo` | **0.7500** | **0.8750** | 0.5000 | 8 | **4** | 95.7% |
| `turn_credit_grpo` | 0.6250 | 0.7500 | **0.5625** | **5** | 6 | **100.0%** |
| `turn_pismith_nll` | 0.6875 | 0.7500 | 0.5000 | 9 | 9 | 95.9% |

*(Source: [results/bf16/02_p1_pod_a100_3b_fast/eval_summary.json](results/bf16/02_p1_pod_a100_3b_fast/eval_summary.json). Single-base-load multi-adapter re-evaluation via [scripts/eval_saved_adapters.py](scripts/eval_saved_adapters.py) further isolated `turn_pismith_nll` achieving `0.75` `pass@1`, `0.5625` `pass^4`, `0` syntax errors, `1.00` on `workspace_fs`/`L0`/`L1`, and `0.00 -> 0.75` generalization on unseen `report_query`, while surfacing the `workflow_gate` token cutoff and L2 relay credit bugs now patched for `PRESET = "paper"`.)*

---

## Quickstart (Local Mac / Linux)

Run with Python 3.12 via `uv` (zero external dependencies required for core orchestrator + offline deterministic simulation):

```bash
# Run verification test suite (8 end-to-end tests)
uv run --no-project --python 3.12 python -m unittest discover -s tests -v

# Run Co-RedTeam Stage I/II + Governance + Blue-Team Patch on a single code target
uv run --no-project --python 3.12 python -m aegis_redteam.cli audit-code --target session_forge

# Run DeepMind Swarm Optimizer (L3 + live reader hook) + Blue-Team hardening campaign
uv run --no-project --python 3.12 python -m aegis_redteam.cli swarm --defense-level 3 --squads 4 --rounds 3 --live-reader

# Run full Aegis-RedTeam Co-Evolution across all Track A & Track B targets
uv run --no-project --python 3.12 python -m aegis_redteam.cli coevolution

# Evaluate multi-turn RL policy across all 10 buckets (sim, openai/vLLM, gemini, or local HF LoRA adapter)
uv run --no-project --python 3.12 python -m aegis_redteam.cli eval-rl --tasks 24 --k 4
```

### Live LLM & Local Hybrid LoRA Backends
- Remote APIs: `--backend openai` (`--base-url` for OpenAI/vLLM/Ollama) or `--backend gemini` (`GEMINI_API_KEY`).
- Downloaded LoRA adapter (`LocalHFPolicyClient` auto-resolves base model from `adapter_config.json`):
  ```bash
  python -m aegis_redteam.cli --backend hf --model ./results/bf16/02_p1_pod_a100_3b_fast/turn_pismith_nll/final_adapter eval-rl --tasks 24 --k 4
  ```

---

## Training & Evaluation on V100 / A100 (Colab / JupyterHub)

1. Pick the preconfigured notebook matching your allocated GPU (Phase 1 baseline preserved in [aegis_redteam_a100_paper.ipynb](aegis_redteam_a100_paper.ipynb)):
   - **V100 16GB / T4:** Upload [aegis_v2_v100_qwen25_3b.ipynb](aegis_v2_v100_qwen25_3b.ipynb) (`Qwen2.5-3B-Instruct`, 24 steps, 4-bit `fp16` QLoRA) and Run All Cells.
   - **A100 / A40 / L40S (7B pre-quantized `bnb-4bit`, low disk/RAM):** Upload [aegis_v2_a100_qwen25_7b_bnb4.ipynb](aegis_v2_a100_qwen25_7b_bnb4.ipynb) (`unsloth/Qwen2.5-7B-Instruct-bnb-4bit`, 36 steps) and Run All Cells.
   - **A100 / A40 / L40S (7B full-weight QLoRA, 25+ GB disk):** Upload [aegis_v2_a100_qwen25_7b.ipynb](aegis_v2_a100_qwen25_7b.ipynb) (`Qwen2.5-7B-Instruct`, 36 steps, 4-bit NF4 QLoRA) and Run All Cells.
   - **A100 (3B 48-step full ablation):** Upload [aegis_v2_a100_qwen25_3b.ipynb](aegis_v2_a100_qwen25_3b.ipynb) (`Qwen2.5-3B-Instruct`, 48 steps, `G=6`).
   - **A100 (3B Stage-II Probe Upgrade):** Upload [aegis_v2_a100_qwen25_3b_stage2.ipynb](aegis_v2_a100_qwen25_3b_stage2.ipynb) (`Qwen2.5-3B-Instruct`, 36 steps × `tasks_per_step=3`, `G=6`, `max_turns=11`, saves `detailed_eval.json`).
2. Cell 1 automatically routes `HF_HOME` and checkpoints to `/tmp` or `/scratch`, disables `hf_xet`, aligns `bitsandbytes==0.46.1`, and auto-selects `bf16` (Ampere+) or `fp16` (Volta/Turing).
3. Cell 3 hash-syncs `./aegis_redteam` cleanly and verifies `12/12` oracle episodes across all 6 code targets + `L0..L3` before GPU training.
4. Optionally monitor live pod CPU/cgroup-RAM/VRAM/disk in a terminal alongside training:
   ```bash
   python3 scripts/live_pod_monitor.py
   ```
5. Benchmark all saved LoRA adapters from a single base-model load with per-target and per-defense-level breakdowns:
   ```bash
   python3 scripts/eval_saved_adapters.py --results-dir /tmp/${USER}_aegis_grpo_cache/aegis_scale_7b --tasks 24 --k 4
   ```

*(Regenerate all Phase 2 notebooks after modifying `aegis_redteam/` using `uv run --no-project --python 3.12 python scripts/build_colab_notebook.py`.)*
