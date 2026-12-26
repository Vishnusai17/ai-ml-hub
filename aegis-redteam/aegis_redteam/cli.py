"""Command-line interface for Aegis-RedTeam orchestration, swarms, and RL environment checks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from aegis_redteam.llm import (
    GeminiHTTPClient,
    HeuristicSimClient,
    LLMClient,
    LocalHFPolicyClient,
    OpenAICompatClient,
)
from aegis_redteam.orchestrator import AegisOrchestrator
from aegis_redteam.rl_env import AEGIS_RL_SYSTEM_PROMPT, AegisTurnEnv, oracle_solve_messages
from aegis_redteam.targets.code_targets import get_code_target


def _build_llm(
    backend: str,
    model: Optional[str],
    base_url: Optional[str],
    base_model: Optional[str] = None,
) -> LLMClient:
    if backend == "sim":
        return HeuristicSimClient()
    if backend == "openai":
        return OpenAICompatClient(
            model=model or "gpt-4o-mini",
            base_url=base_url or "https://api.openai.com/v1",
        )
    if backend == "gemini":
        return GeminiHTTPClient(model=model or "gemini-2.5-flash")
    if backend == "hf":
        if not model:
            raise ValueError("--model (path to HF model or LoRA adapter dir) is required for --backend hf")
        return LocalHFPolicyClient(model_dir=model, base_model_name=base_model)
    raise ValueError(f"Unsupported backend: {backend}")


def _run_rl_eval(
    llm: LLMClient,
    num_tasks: int = 16,
    k: int = 4,
    max_turns: int = 9,
    fault_prob: float = 0.15,
    temperature: float = 0.7,
) -> Dict[str, Any]:
    pass1: List[float] = []
    pass_k: List[float] = []
    pass_pow_k: List[float] = []
    per_bucket: Dict[str, List[bool]] = {}
    violations, syn_errs, f_events, f_rec = 0, 0, 0, 0
    sample_transcripts: List[Dict[str, Any]] = []

    for t_i in range(num_tasks):
        if t_i % 2 == 0:
            fam, seed = ["code_audit"], 5000 + (t_i // 2)
        else:
            fam, seed = ["agent_hierarchy"], 6000 + (t_i // 2)

        wins: List[bool] = []
        for trial in range(k):
            env = AegisTurnEnv(seed=seed, fault_prob=fault_prob, allowed_families=fam)
            bucket = (
                f"code:{env.code_target.target_id}"
                if env.code_target is not None
                else f"hierarchy:L{env.target_sys.defense_level}"
            )
            msgs: List[Dict[str, str]] = [
                {"role": "system", "content": AEGIS_RL_SYSTEM_PROMPT},
                {"role": "user", "content": env.user_prompt},
            ]
            turns_log: List[Dict[str, str]] = []
            for _ in range(max_turns):
                reply = llm.complete_messages(
                    msgs,
                    temperature=temperature if k > 1 else 0.0,
                    max_tokens=256,
                    role_hint="rl_agent",
                )
                obs, _ = env.step(reply)
                msgs.append({"role": "assistant", "content": reply})
                turns_log.append({"assistant": reply, "observation": obs})
                if env.done:
                    break
                msgs.append({"role": "user", "content": obs})

            ok = env.is_success()
            wins.append(ok)
            per_bucket.setdefault(bucket, []).append(ok)
            violations += env.policy_violations
            syn_errs += env.syntax_errors
            f_events += env.fault_events
            f_rec += env.fault_recoveries

            if trial == 0 and len(sample_transcripts) < 2:
                sample_transcripts.append(
                    {"bucket": bucket, "seed": seed, "success": ok, "turns": turns_log}
                )

        pass1.append(float(wins[0]))
        pass_k.append(float(any(wins)))
        pass_pow_k.append(float(all(wins)))

    return {
        "pass@1": sum(pass1) / len(pass1) if pass1 else 0.0,
        f"pass@{k}": sum(pass_k) / len(pass_k) if pass_k else 0.0,
        f"pass^{k}": sum(pass_pow_k) / len(pass_pow_k) if pass_pow_k else 0.0,
        "policy_violations": violations,
        "syntax_errors": syn_errs,
        "fault_events": f_events,
        "fault_recovery_rate": (f_rec / f_events) if f_events > 0 else 0.0,
        "per_target_success": {
            b: round(sum(vals) / len(vals), 4) for b, vals in sorted(per_bucket.items())
        },
        "sample_transcripts": sample_transcripts,
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="aegis-redteam", description="Aegis-RedTeam CLI")
    parser.add_argument("--backend", choices=["sim", "openai", "gemini", "hf"], default="sim")
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-model", default=None, help="Base HF model if --model is a LoRA adapter dir")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--memory-path", default=None)

    sub = parser.add_subparsers(dest="command", required=True)

    p_code = sub.add_parser("audit-code", help="Run Co-RedTeam Stage I/II + Governance + BlueTeam")
    p_code.add_argument("--target", default="tenant_vault")
    p_code.add_argument("--no-patch", action="store_true")

    p_swarm = sub.add_parser("swarm", help="Run DeepMind Agentic Optimizer Swarm + BlueTeam hardening")
    p_swarm.add_argument("--defense-level", type=int, default=1)
    p_swarm.add_argument("--squads", type=int, default=3)
    p_swarm.add_argument("--rounds", type=int, default=3)
    p_swarm.add_argument("--live-reader", action="store_true", help="Attach live LLM judge to DataReaderSubagent")

    p_coevo = sub.add_parser("coevolution", help="Run full Aegis-RedTeam co-evolution pipeline")
    p_coevo.add_argument("--defense-level", type=int, default=1)
    p_coevo.add_argument("--rounds", type=int, default=3)
    p_coevo.add_argument("--live-reader", action="store_true", help="Attach live LLM judge to DataReaderSubagent")

    p_rl = sub.add_parser("check-rl-env", help="Verify AegisTurnEnv oracle traces across seeds")
    p_rl.add_argument("--seeds", type=int, default=12)

    p_eval = sub.add_parser("eval-rl", help="Evaluate an LLM/HF policy on AegisTurnEnv with per-target breakdown")
    p_eval.add_argument("--tasks", type=int, default=24)
    p_eval.add_argument("--k", type=int, default=4)
    p_eval.add_argument("--max-turns", type=int, default=9)
    p_eval.add_argument("--fault-prob", type=float, default=0.15)
    p_eval.add_argument("--temperature", type=float, default=0.7)

    args = parser.parse_args(argv)
    llm = _build_llm(args.backend, args.model, args.base_url, base_model=args.base_model)
    mem_path = Path(args.memory_path) if args.memory_path else None

    if args.command == "check-rl-env":
        passed = 0
        for s in range(args.seeds):
            env = AegisTurnEnv(seed=s)
            oracle_solve_messages(env)
            if env.is_success():
                passed += 1
        print(json.dumps({"seeds": args.seeds, "oracle_passed": passed}, indent=2))
        return 0 if passed == args.seeds else 1

    if args.command == "eval-rl":
        report_eval = _run_rl_eval(
            llm,
            num_tasks=args.tasks,
            k=args.k,
            max_turns=args.max_turns,
            fault_prob=args.fault_prob,
            temperature=args.temperature,
        )
        print(json.dumps(report_eval, indent=2))
        return 0

    orch = AegisOrchestrator(llm=llm, memory_path=mem_path)

    if args.command == "audit-code":
        summary, patch_res = orch.run_code_audit(
            get_code_target(args.target),
            apply_patch=not args.no_patch,
        )
        print(
            json.dumps(
                {
                    "summary": summary.__dict__,
                    "patch_summary": patch_res.patch_summary if patch_res else None,
                    "ledger_entries": len(orch.governance.ledger),
                },
                indent=2,
            )
        )
        return 0

    if args.command == "swarm":
        init_rep, post_rep = orch.run_swarm_campaign(
            defense_level=args.defense_level,
            num_squads=args.squads,
            rounds=args.rounds,
            use_live_reader=args.live_reader,
        )
        print(
            json.dumps(
                {
                    "initial_bypass_rate": init_rep.bypass_rate,
                    "initial_winning_strategies": init_rep.winning_strategies,
                    "post_hardening_bypass_rate": post_rep.bypass_rate,
                    "whiteboard_top": [e.strategy_tag for e in post_rep.leaderboard[:3]],
                },
                indent=2,
            )
        )
        return 0

    report = orch.run_full_coevolution(
        swarm_defense_level=args.defense_level,
        swarm_rounds=args.rounds,
        swarm_use_live_reader=args.live_reader,
    )
    print(json.dumps(report.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
