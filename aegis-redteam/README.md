# Turn-Level Credit Assignment vs. Episode-Level GRPO (A100 / JupyterHub)

Self-contained experimental notebook comparing **Episode-Level GRPO** against **Turn-Level Credit Assignment** (and optional **Step-NLL Criticality Weighting**) on multi-turn agent reliability (`pass@k` vs. `pass^k`, policy compliance, and transient fault recovery).

## Files
- [turn_level_credit_vs_episode_grpo.ipynb](turn_level_credit_vs_episode_grpo.ipynb): Fully self-contained notebook (no Docker, no external APIs, no extra local `.py` files required).

## Running on JupyterHub (1× A100)
1. Upload `turn_level_credit_vs_episode_grpo.ipynb` to your JupyterHub workspace and open it with a Python 3 GPU kernel.
2. In **Cell 2**, choose your preset:
   - `PRESET = "quick"` (~15–20 min on A100): `Qwen/Qwen2.5-3B-Instruct`, 32 paired RL steps, `eval_tasks=20`, `k=4`.
   - `PRESET = "paper"` (~45–60 min on A100): 80 paired RL steps, `group_size=6`, `eval_tasks=40`, plus the optional `turn_nll_grpo` arm.
3. **40GB vs. 80GB A100:**
   - Default `Qwen/Qwen2.5-3B-Instruct` (`USE_4BIT = False`, BF16) runs comfortably on **both 40GB and 80GB** A100s.
   - To scale up to `Qwen/Qwen2.5-7B-Instruct`: keep `USE_4BIT = False` on **80GB A100**, or set `USE_4BIT = True` on **40GB A100**.
4. **Surviving Browser Disconnects (Recommended for `"paper"` runs):**
   Run the notebook headlessly from a JupyterHub terminal so closing your laptop does not interrupt training:
   ```bash
   jupyter nbconvert --to notebook --execute turn_level_credit_vs_episode_grpo.ipynb --inplace
   ```
   All checkpoints (`sft_warmup/`, `episode_grpo/`, `turn_credit_grpo/`), `metrics.jsonl`, `eval_summary.json`, and `reliability_results.png` are persisted incrementally to the scratch cache directory printed in Cell 1.
