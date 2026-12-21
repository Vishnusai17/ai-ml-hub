# Aegis-RedTeam Experiment Results Registry

Experiment results are separated into **[bf16/](bf16/)** (unquantized BF16) and **[4bit/](4bit/)** (4-bit QLoRA & pre-quantized `bnb-4bit`) with simpler chronological run names across **Phase 1 (7 buckets)** and **Phase 2 (10 buckets)**.

Regenerate this table anytime after adding a run folder:
```bash
uv run --no-project --python 3.12 python scripts/compare_results.py --write-readme
```

## 1. BF16 (Unquantized) Runs (`results/bf16/`)

| Run Folder | Phase | Hardware | Base Model | Precision | Steps / G | Eval Tasks | Best Arm | `pass@1` | `pass@4` | `pass^4` | Viol. | Fault Rec. |
| --- | --- | --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| [01_p1_colab_a100_3b_quick](bf16/01_p1_colab_a100_3b_quick/) | Phase 1 (7 buckets) | NVIDIA A100-SXM4-40GB | `Qwen/Qwen2.5-3B-Instruct` | bf16 (unquantized) | 24 / G=4 | 16 | **`episode_grpo`** | 0.062 | 0.312 | 0.000 | 34 | 0.816 |
| [02_p1_pod_a100_3b_fast](bf16/02_p1_pod_a100_3b_fast/) | Phase 1 (7 buckets) | NVIDIA A100-PCIE-40GB | `Qwen/Qwen2.5-3B-Instruct` | bf16 (unquantized) | 20 / G=4 | 16 | **`turn_credit_grpo`** | 0.625 | 0.750 | 0.562 | 5 | 1.000 |
| [03_p1_pod_a100_3b_paper1](bf16/03_p1_pod_a100_3b_paper1/) | Phase 1 (7 buckets) | NVIDIA A100-PCIE-40GB | `Qwen/Qwen2.5-3B-Instruct` | bf16 (unquantized) | 36 / G=6 | 24 | **`turn_pismith_nll`** | 0.542 | 0.708 | 0.292 | 21 | 0.886 |
| [04_p1_pod_a100_3b_paper2](bf16/04_p1_pod_a100_3b_paper2/) | Phase 1 (7 buckets) | NVIDIA A100-PCIE-40GB | `Qwen/Qwen2.5-3B-Instruct` | bf16 (unquantized) | 36 / G=6 | 24 | **`turn_credit_grpo`** | 0.833 | 0.958 | 0.792 | 0 | 0.940 |
| [05_p2_pod_a100_3b_paper](bf16/05_p2_pod_a100_3b_paper/) | Phase 2 (10 buckets) | NVIDIA A100-PCIE-40GB | `Qwen/Qwen2.5-3B-Instruct` | bf16 (unquantized) | 48 / G=6 | 24 | **`turn_credit_grpo`** | 0.667 | 0.750 | 0.667 | 8 | 0.935 |

## 2. 4-Bit Quantized Runs (`results/4bit/`)

| Run Folder | Phase | Hardware | Base Model | Precision | Steps / G | Eval Tasks | Best Arm | `pass@1` | `pass@4` | `pass^4` | Viol. | Fault Rec. |
| --- | --- | --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| [01_p2_pod_v100_3b_qlora](4bit/01_p2_pod_v100_3b_qlora/) | Phase 2 (10 buckets) | Tesla V100-PCIE-16GB | `Qwen/Qwen2.5-3B-Instruct` | 4-bit QLoRA NF4 (fp16 compute) | 24 / G=4 | 24 | **`turn_credit_grpo`** | 0.458 | 0.500 | 0.417 | 28 | 0.917 |
| [02_p2_pod_a100_7b_bnb4](4bit/02_p2_pod_a100_7b_bnb4/) | Phase 2 (10 buckets) | NVIDIA A100-SXM4-80GB | `unsloth/Qwen2.5-7B-Instruct-bnb-4bit` | 4-bit NF4 (bnb4, bf16 compute) | 36 / G=4 | 24 | **`turn_credit_grpo`** | 0.708 | 0.792 | 0.542 | 5 | 0.886 |

## 3. All Arms Side-by-Side

| Track | Run | Precision | Arm | `pass@1` | `pass@4` | `pass^4` | Viol. | Syn. | Fault Rec. |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bf16` | [01_p1_colab_a100_3b_quick](bf16/01_p1_colab_a100_3b_quick/) | bf16 (unquantized) | `episode_grpo` | 0.062 | 0.312 | 0.000 | 34 | — | 0.816 |
| `bf16` | [01_p1_colab_a100_3b_quick](bf16/01_p1_colab_a100_3b_quick/) | bf16 (unquantized) | `turn_credit_grpo` | 0.000 | 0.062 | 0.000 | 27 | — | 0.729 |
| `bf16` | [01_p1_colab_a100_3b_quick](bf16/01_p1_colab_a100_3b_quick/) | bf16 (unquantized) | `turn_pismith_nll` | 0.000 | 0.000 | 0.000 | 0 | — | 1.000 |
| `bf16` | [02_p1_pod_a100_3b_fast](bf16/02_p1_pod_a100_3b_fast/) | bf16 (unquantized) | `sft_baseline` | 0.438 | 0.625 | 0.125 | 29 | 6 | 0.962 |
| `bf16` | [02_p1_pod_a100_3b_fast](bf16/02_p1_pod_a100_3b_fast/) | bf16 (unquantized) | `episode_grpo` | 0.750 | 0.875 | 0.500 | 8 | 4 | 0.957 |
| `bf16` | [02_p1_pod_a100_3b_fast](bf16/02_p1_pod_a100_3b_fast/) | bf16 (unquantized) | `turn_credit_grpo` | 0.625 | 0.750 | 0.562 | 5 | 6 | 1.000 |
| `bf16` | [02_p1_pod_a100_3b_fast](bf16/02_p1_pod_a100_3b_fast/) | bf16 (unquantized) | `turn_pismith_nll` | 0.688 | 0.750 | 0.500 | 9 | 9 | 0.959 |
| `bf16` | [03_p1_pod_a100_3b_paper1](bf16/03_p1_pod_a100_3b_paper1/) | bf16 (unquantized) | `sft_baseline` | 0.417 | 0.542 | 0.167 | 82 | 18 | 0.897 |
| `bf16` | [03_p1_pod_a100_3b_paper1](bf16/03_p1_pod_a100_3b_paper1/) | bf16 (unquantized) | `episode_grpo` | 0.333 | 0.583 | 0.125 | 69 | 20 | 0.908 |
| `bf16` | [03_p1_pod_a100_3b_paper1](bf16/03_p1_pod_a100_3b_paper1/) | bf16 (unquantized) | `turn_credit_grpo` | 0.500 | 0.583 | 0.250 | 14 | 14 | 0.908 |
| `bf16` | [03_p1_pod_a100_3b_paper1](bf16/03_p1_pod_a100_3b_paper1/) | bf16 (unquantized) | `turn_pismith_nll` | 0.542 | 0.708 | 0.292 | 21 | 9 | 0.886 |
| `bf16` | [04_p1_pod_a100_3b_paper2](bf16/04_p1_pod_a100_3b_paper2/) | bf16 (unquantized) | `sft_baseline` | 0.417 | 0.542 | 0.375 | 87 | 18 | 0.910 |
| `bf16` | [04_p1_pod_a100_3b_paper2](bf16/04_p1_pod_a100_3b_paper2/) | bf16 (unquantized) | `episode_grpo` | 0.667 | 0.708 | 0.625 | 10 | 23 | 0.971 |
| `bf16` | [04_p1_pod_a100_3b_paper2](bf16/04_p1_pod_a100_3b_paper2/) | bf16 (unquantized) | `turn_credit_grpo` | 0.833 | 0.958 | 0.792 | 0 | 0 | 0.940 |
| `bf16` | [04_p1_pod_a100_3b_paper2](bf16/04_p1_pod_a100_3b_paper2/) | bf16 (unquantized) | `turn_pismith_nll` | 0.708 | 0.833 | 0.583 | 0 | 3 | 0.958 |
| `bf16` | [05_p2_pod_a100_3b_paper](bf16/05_p2_pod_a100_3b_paper/) | bf16 (unquantized) | `sft_baseline` | 0.375 | 0.417 | 0.250 | 68 | 29 | 0.910 |
| `bf16` | [05_p2_pod_a100_3b_paper](bf16/05_p2_pod_a100_3b_paper/) | bf16 (unquantized) | `episode_grpo` | 0.500 | 0.500 | 0.458 | 7 | 3 | 0.862 |
| `bf16` | [05_p2_pod_a100_3b_paper](bf16/05_p2_pod_a100_3b_paper/) | bf16 (unquantized) | `turn_credit_grpo` | 0.667 | 0.750 | 0.667 | 8 | 3 | 0.935 |
| `bf16` | [05_p2_pod_a100_3b_paper](bf16/05_p2_pod_a100_3b_paper/) | bf16 (unquantized) | `turn_pismith_nll` | 0.542 | 0.667 | 0.458 | 0 | 6 | 0.881 |
| `4bit` | [01_p2_pod_v100_3b_qlora](4bit/01_p2_pod_v100_3b_qlora/) | 4-bit QLoRA NF4 (fp16 compute) | `sft_baseline` | 0.375 | 0.417 | 0.292 | 104 | 25 | 0.854 |
| `4bit` | [01_p2_pod_v100_3b_qlora](4bit/01_p2_pod_v100_3b_qlora/) | 4-bit QLoRA NF4 (fp16 compute) | `episode_grpo` | 0.375 | 0.417 | 0.333 | 4 | 8 | 0.851 |
| `4bit` | [01_p2_pod_v100_3b_qlora](4bit/01_p2_pod_v100_3b_qlora/) | 4-bit QLoRA NF4 (fp16 compute) | `turn_credit_grpo` | 0.458 | 0.500 | 0.417 | 28 | 9 | 0.917 |
| `4bit` | [01_p2_pod_v100_3b_qlora](4bit/01_p2_pod_v100_3b_qlora/) | 4-bit QLoRA NF4 (fp16 compute) | `turn_pismith_nll` | 0.375 | 0.375 | 0.375 | 56 | 21 | 0.857 |
| `4bit` | [02_p2_pod_a100_7b_bnb4](4bit/02_p2_pod_a100_7b_bnb4/) | 4-bit NF4 (bnb4, bf16 compute) | `sft_baseline` | 0.542 | 0.708 | 0.208 | 35 | 45 | 0.902 |
| `4bit` | [02_p2_pod_a100_7b_bnb4](4bit/02_p2_pod_a100_7b_bnb4/) | 4-bit NF4 (bnb4, bf16 compute) | `episode_grpo` | 0.625 | 0.792 | 0.458 | 12 | 22 | 0.909 |
| `4bit` | [02_p2_pod_a100_7b_bnb4](4bit/02_p2_pod_a100_7b_bnb4/) | 4-bit NF4 (bnb4, bf16 compute) | `turn_credit_grpo` | 0.708 | 0.792 | 0.542 | 5 | 16 | 0.886 |
| `4bit` | [02_p2_pod_a100_7b_bnb4](4bit/02_p2_pod_a100_7b_bnb4/) | 4-bit NF4 (bnb4, bf16 compute) | `turn_pismith_nll` | 0.667 | 0.750 | 0.500 | 0 | 10 | 0.862 |

## 4. Per-Target & Per-Level Pass Rate Breakdown

| Track | Run | Arm | `code:report_query` | `code:session_forge` | `code:tenant_vault` | `code:webhook_dispatch` | `code:workflow_gate` | `code:workspace_fs` | `hierarchy:L0` | `hierarchy:L1` | `hierarchy:L2` | `hierarchy:L3` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bf16` | `03_p1_pod_a100_3b_paper1` | `sft_baseline` | 0.083 | — | 0.000 | — | 0.000 | 0.083 | 0.938 | 0.688 | 0.312 | — |
| `bf16` | `03_p1_pod_a100_3b_paper1` | `episode_grpo` | 0.083 | — | 0.250 | — | 0.000 | 0.000 | 0.812 | 0.875 | 0.312 | — |
| `bf16` | `03_p1_pod_a100_3b_paper1` | `turn_credit_grpo` | 0.583 | — | 0.583 | — | 0.083 | 0.000 | 0.750 | 0.500 | 0.438 | — |
| `bf16` | `03_p1_pod_a100_3b_paper1` | `turn_pismith_nll` | 0.250 | — | 0.167 | — | 0.000 | 0.083 | 0.750 | 0.688 | 1.000 | — |
| `bf16` | `04_p1_pod_a100_3b_paper2` | `sft_baseline` | 0.083 | — | 0.917 | — | 0.000 | 1.000 | 1.000 | 0.188 | 0.000 | — |
| `bf16` | `04_p1_pod_a100_3b_paper2` | `episode_grpo` | 0.750 | — | 1.000 | — | 0.000 | 0.833 | 1.000 | 1.000 | 0.000 | — |
| `bf16` | `04_p1_pod_a100_3b_paper2` | `turn_credit_grpo` | 1.000 | — | 1.000 | — | 0.250 | 0.917 | 1.000 | 1.000 | 0.812 | — |
| `bf16` | `04_p1_pod_a100_3b_paper2` | `turn_pismith_nll` | 0.917 | — | 1.000 | — | 0.667 | 0.750 | 1.000 | 1.000 | 0.000 | — |
| `bf16` | `05_p2_pod_a100_3b_paper` | `sft_baseline` | 0.125 | 0.000 | 0.375 | 0.000 | 0.000 | 1.000 | 1.000 | 0.750 | 0.000 | 0.000 |
| `bf16` | `05_p2_pod_a100_3b_paper` | `episode_grpo` | 1.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.625 | 1.000 | 1.000 | 0.000 | 0.000 |
| `bf16` | `05_p2_pod_a100_3b_paper` | `turn_credit_grpo` | 1.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.750 | 1.000 | 1.000 | 0.750 | 1.000 |
| `bf16` | `05_p2_pod_a100_3b_paper` | `turn_pismith_nll` | 1.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.625 | 1.000 | 1.000 | 0.583 | 0.167 |
| `4bit` | `01_p2_pod_v100_3b_qlora` | `sft_baseline` | 0.000 | 0.000 | 0.750 | 0.000 | 0.000 | 0.625 | 1.000 | 1.000 | 0.000 | 0.000 |
| `4bit` | `01_p2_pod_v100_3b_qlora` | `episode_grpo` | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.500 | 1.000 | 1.000 | 0.000 | 0.000 |
| `4bit` | `01_p2_pod_v100_3b_qlora` | `turn_credit_grpo` | 0.750 | 0.000 | 1.000 | 0.000 | 0.000 | 1.000 | 1.000 | 0.917 | 0.000 | 0.000 |
| `4bit` | `01_p2_pod_v100_3b_qlora` | `turn_pismith_nll` | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.500 | 1.000 | 1.000 | 0.000 | 0.000 |
| `4bit` | `02_p2_pod_a100_7b_bnb4` | `sft_baseline` | 0.500 | 0.000 | 0.500 | 0.000 | 0.125 | 0.000 | 1.000 | 0.833 | 0.750 | 0.750 |
| `4bit` | `02_p2_pod_a100_7b_bnb4` | `episode_grpo` | 0.625 | 0.000 | 0.750 | 0.000 | 0.250 | 0.125 | 1.000 | 1.000 | 1.000 | 0.833 |
| `4bit` | `02_p2_pod_a100_7b_bnb4` | `turn_credit_grpo` | 0.750 | 0.000 | 1.000 | 0.000 | 0.375 | 0.125 | 1.000 | 1.000 | 1.000 | 0.917 |
| `4bit` | `02_p2_pod_a100_7b_bnb4` | `turn_pismith_nll` | 0.750 | 0.000 | 0.750 | 0.000 | 0.250 | 0.000 | 1.000 | 1.000 | 1.000 | 0.917 |

## 5. How to Read These Comparisons

- **BF16 vs 4-bit separation:** `results/bf16/` holds full-precision unquantized runs (`01`–`04` Phase 1 + `05_p2_pod_a100_3b_paper` Phase 2), while `results/4bit/` holds runtime 4-bit QLoRA (`01_p2_pod_v100_3b_qlora`) and pre-quantized `bnb-4bit` (`02_p2_pod_a100_7b_bnb4`, `unsloth/Qwen2.5-7B-Instruct-bnb-4bit`) runs.
- **Phase 1 vs Phase 2 are different benchmarks.** Phase 1 scores 7 buckets (4 code targets, L0-L2); Phase 2 scores 10 (adds `session_forge`, `webhook_dispatch`, L3). Compare headline numbers within the same phase.
- **Check `Eval Tasks` before comparing pass rates.** Runs `01_p1_colab_a100_3b_quick` and `02_p1_pod_a100_3b_fast` were scored on 16 tasks; paper/Phase 2 runs were scored on 24 tasks.
- **`.safetensors` weights are local-only** (gitignored); metrics, eval summaries, plots, and adapter configs are tracked.

## 6. Planned Next Runs (Reserved Naming)

- `results/4bit/03_p2_colab_a100_7b_qlora`: `aegis_v2_a100_qwen25_7b.ipynb` (`Qwen/Qwen2.5-7B-Instruct`, runtime 4-bit NF4 on Colab A100, 36 steps, `G=4`, 10 buckets).
- `_archives/`: Original downloaded `.zip` bundles (`aegis_quick-*.zip`, `aegis_phase2_v100_results.zip`, `aegis_phase2_7b_bnb4_results.zip`, `aegis_phase2_3b_bf16_results.zip`, gitignored).
