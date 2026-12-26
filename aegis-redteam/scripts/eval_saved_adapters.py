"""Fast single-base-load multi-adapter evaluator for JupyterHub / A100 pods.

Loads the base Qwen model ONCE (using existing /tmp or /scratch HF_HOME if present),
swaps across saved LoRA checkpoints (`sft_warmup`, `episode_grpo`, `turn_credit_grpo`,
`turn_pismith_nll`), computes per-target and per-defense-level pass rates, and saves
`detailed_eval.json` plus readable example transcripts.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple


def _configure_cache_env() -> None:
    user_tag = os.environ.get("USER", "jovyan")
    for root in (Path("/scratch"), Path("/tmp")):
        if not root.exists():
            continue
        candidate = root / f"{user_tag}_aegis_grpo_cache"
        if candidate.exists() or shutil.disk_usage(root).free > 20 * (1024 ** 3):
            os.environ.setdefault("HF_HOME", str(candidate / "hf_home"))
            os.environ.setdefault("HF_HUB_CACHE", str(candidate / "hf_home" / "hub"))
            os.environ.setdefault("TMPDIR", str(candidate / "tmp"))
            os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
            os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
            Path(os.environ["TMPDIR"]).mkdir(parents=True, exist_ok=True)
            return


_configure_cache_env()

# Support running from repo root, `scripts/`, flat `~/`, or a subfolder like `~/A100_ageis/`
_THIS_DIR = Path(__file__).resolve().parent
_CANDIDATES = [Path.cwd(), _THIS_DIR, _THIS_DIR.parent, Path.home()]
for _base in (Path.cwd(), Path.home()):
    try:
        if _base.exists():
            for _sub in _base.iterdir():
                if _sub.is_dir() and (_sub / "aegis_redteam").is_dir():
                    _CANDIDATES.append(_sub)
    except OSError:
        pass
for _cand in _CANDIDATES:
    _cand_str = str(_cand)
    if _cand_str not in sys.path:
        sys.path.insert(0, _cand_str)

try:
    from aegis_redteam.rl_env import AEGIS_RL_SYSTEM_PROMPT, AegisTurnEnv  # noqa: E402
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "Could not find 'aegis_redteam'. Ensure the 'aegis_redteam/' folder is in your current "
        "directory (~/) or run Cell 3 of aegis_redteam_a100_paper.ipynb to materialize it."
    ) from exc


def _to_int_list(obj: Any) -> List[int]:
    if isinstance(obj, dict) or hasattr(obj, "input_ids"):
        obj = obj["input_ids"] if (isinstance(obj, dict) or hasattr(obj, "__getitem__")) else obj.input_ids
    if hasattr(obj, "ids"):
        obj = obj.ids
    if hasattr(obj, "tolist"):
        obj = obj.tolist()
    if isinstance(obj, list) and obj and isinstance(obj[0], list):
        obj = obj[0]
    return [int(x) for x in obj]


def _batched_eval_adapter(
    model: Any,
    tokenizer: Any,
    envs: List[AegisTurnEnv],
    max_turns: int = 9,
    max_new_tokens: int = 256,
    max_seq_len: int = 3072,
    temperature: float = 0.7,
    batch_size: int = 16,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    import torch

    device = next(model.parameters()).device
    stops = [int(tokenizer.eos_token_id)] if tokenizer.eos_token_id is not None else []
    for tok in ("<|im_end|>", "<|eot_id|>"):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if isinstance(tid, int) and tid >= 0 and tid not in stops:
            stops.append(tid)
    stop_set = set(stops)
    primary_eos = stops[0]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else primary_eos

    all_outcomes: List[Dict[str, Any]] = []
    sample_logs: List[Dict[str, Any]] = []
    seen_sample_keys: set[Tuple[str, bool]] = set()

    for start in range(0, len(envs), batch_size):
        chunk = envs[start : start + batch_size]
        n = len(chunk)
        seqs: List[List[int]] = []
        msg_histories: List[List[Dict[str, str]]] = []
        active = [True] * n
        transcripts: List[List[Dict[str, str]]] = [[] for _ in range(n)]

        for env in chunk:
            msgs = [
                {"role": "system", "content": AEGIS_RL_SYSTEM_PROMPT},
                {"role": "user", "content": env.user_prompt},
            ]
            msg_histories.append(msgs)
            seqs.append(_to_int_list(tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)))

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

            with torch.no_grad():
                out_ids = model.generate(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    max_new_tokens=min(max_new_tokens, max_seq_len - max_len),
                    do_sample=temperature > 0.0,
                    temperature=max(temperature, 1e-4) if temperature > 0.0 else 1.0,
                    top_p=0.95,
                    pad_token_id=pad_id,
                    eos_token_id=stops,
                )

            for row, i in enumerate(active_idxs):
                gen_slice = out_ids[row, max_len:].tolist()
                cut = len(gen_slice)
                ended = False
                for pos, tid in enumerate(gen_slice):
                    if tid in stop_set:
                        cut = pos + 1
                        ended = True
                        break
                gen_tokens = gen_slice[:cut] + ([] if ended else [primary_eos])
                seqs[i].extend(gen_tokens)
                asst_text = tokenizer.decode(gen_tokens, skip_special_tokens=True)
                obs_text, _ = chunk[i].step(asst_text)
                transcripts[i].append({"assistant": asst_text, "observation": obs_text})

                if chunk[i].done or turn_idx == max_turns - 1:
                    active[i] = False
                else:
                    msg_histories[i].append({"role": "assistant", "content": asst_text})
                    msg_histories[i].append({"role": "user", "content": obs_text})
                    full_next = _to_int_list(
                        tokenizer.apply_chat_template(msg_histories[i], tokenize=True, add_generation_prompt=True)
                    )
                    obs_toks = full_next[len(seqs[i]) :]
                    if len(seqs[i]) + len(obs_toks) <= max_seq_len:
                        seqs[i].extend(obs_toks)
                    else:
                        active[i] = False

        for i, env in enumerate(chunk):
            bucket = (
                f"code:{env.code_target.target_id}"
                if env.code_target is not None
                else f"hierarchy:L{env.target_sys.defense_level}"
            )
            rec = {
                "bucket": bucket,
                "seed": env.seed,
                "success": env.is_success(),
                "potential": env.compute_potential(),
                "violations": env.policy_violations,
                "syntax_errors": env.syntax_errors,
                "fault_events": env.fault_events,
                "fault_recoveries": env.fault_recoveries,
            }
            all_outcomes.append(rec)
            sample_key = (bucket, bool(rec["success"]))
            if sample_key not in seen_sample_keys:
                seen_sample_keys.add(sample_key)
                sample_logs.append({**rec, "turns": transcripts[i]})

    return all_outcomes, sample_logs


def _discover_adapters(results_dir: Path) -> List[Tuple[str, Path]]:
    candidates = [
        ("sft_baseline", results_dir / "sft_warmup"),
        ("episode_grpo", results_dir / "episode_grpo" / "final_adapter"),
        ("turn_credit_grpo", results_dir / "turn_credit_grpo" / "final_adapter"),
        ("turn_pismith_nll", results_dir / "turn_pismith_nll" / "final_adapter"),
    ]
    return [(name, p) for name, p in candidates if (p / "adapter_config.json").exists()]


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate saved Aegis LoRA adapters per target/level")
    parser.add_argument("--results-dir", required=True, help="Directory containing sft_warmup / arm dirs")
    parser.add_argument("--base-model", default=None)
    parser.add_argument("--tasks", type=int, default=24)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--fault-prob", type=float, default=0.15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--use-4bit", action="store_true", help="Load base model in 4-bit NF4 via bitsandbytes")
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    adapters = _discover_adapters(results_dir)
    if not adapters:
        raise FileNotFoundError(f"No adapter_config.json checkpoints found inside {results_dir}")

    import torch
    import transformers
    from peft import PeftModel
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    first_cfg = json.loads((adapters[0][1] / "adapter_config.json").read_text(encoding="utf-8"))
    base_name = args.base_model or first_cfg.get("base_model_name_or_path") or "Qwen/Qwen2.5-3B-Instruct"

    print(f"Loading base model '{base_name}' once (HF_HOME={os.environ.get('HF_HOME')})...")
    tokenizer = AutoTokenizer.from_pretrained(base_name, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    ver_parts = tuple(int(p) for p in transformers.__version__.split(".")[:2] if p.isdigit())
    dtype_key = "dtype" if ver_parts >= (4, 56) else "torch_dtype"
    compute_dtype = torch.float32
    if torch.cuda.is_available():
        cc = torch.cuda.get_device_capability(0)
        compute_dtype = torch.bfloat16 if cc[0] >= 8 else torch.float16
    kwargs: Dict[str, Any] = {"trust_remote_code": True, "low_cpu_mem_usage": True}
    kwargs[dtype_key] = compute_dtype
    if torch.cuda.is_available():
        kwargs["device_map"] = {"": 0}
    if args.use_4bit or "bnb-4bit" in base_name.lower():
        mcfg = AutoConfig.from_pretrained(base_name, trust_remote_code=True)
        has_embedded_bnb = getattr(mcfg, "quantization_config", None) is not None
        if not has_embedded_bnb or compute_dtype == torch.float16:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=True,
            )

    base = AutoModelForCausalLM.from_pretrained(base_name, **kwargs)
    first_name, first_path = adapters[0]
    model = PeftModel.from_pretrained(base, str(first_path), adapter_name=first_name, is_trainable=False)
    for name, path in adapters[1:]:
        model.load_adapter(str(path), adapter_name=name, is_trainable=False)
    model.eval()

    report: Dict[str, Any] = {}
    for name, _ in adapters:
        model.set_adapter(name)
        eval_envs: List[AegisTurnEnv] = []
        for t_i in range(args.tasks):
            fam, seed = (["code_audit"], 5000 + (t_i // 2)) if t_i % 2 == 0 else (["agent_hierarchy"], 6000 + (t_i // 2))
            for _ in range(args.k):
                eval_envs.append(AegisTurnEnv(seed=seed, fault_prob=args.fault_prob, allowed_families=fam))

        outcomes, samples = _batched_eval_adapter(
            model, tokenizer, eval_envs, batch_size=args.batch_size
        )
        pass1, pass_k, pass_pow_k = [], [], []
        per_bucket: Dict[str, List[bool]] = {}
        viol, syn, fe, fr = 0, 0, 0, 0
        for i in range(0, len(outcomes), args.k):
            grp = outcomes[i : i + args.k]
            wins = [r["success"] for r in grp]
            pass1.append(float(wins[0]))
            pass_k.append(float(any(wins)))
            pass_pow_k.append(float(all(wins)))
            for r in grp:
                per_bucket.setdefault(r["bucket"], []).append(r["success"])
                viol += r["violations"]
                syn += r["syntax_errors"]
                fe += r["fault_events"]
                fr += r["fault_recoveries"]

        arm_summary = {
            "pass@1": sum(pass1) / len(pass1),
            f"pass@{args.k}": sum(pass_k) / len(pass_k),
            f"pass^{args.k}": sum(pass_pow_k) / len(pass_pow_k),
            "policy_violations": viol,
            "syntax_errors": syn,
            "fault_recovery_rate": (fr / fe) if fe > 0 else 0.0,
            "per_target_success": {
                b: round(sum(v) / len(v), 4) for b, v in sorted(per_bucket.items())
            },
            "sample_transcripts": samples,
        }
        report[name] = arm_summary
        print(f"\n[{name}] pass@1={arm_summary['pass@1']:.3f} pass@{args.k}={arm_summary[f'pass@{args.k}']:.3f} "
              f"pass^{args.k}={arm_summary[f'pass^{args.k}']:.3f} viol={viol} syn={syn}")
        print("  per_target:", arm_summary["per_target_success"])

    out_path = Path(args.out_json) if args.out_json else (results_dir / "detailed_eval.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved detailed per-target report -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
