"""End-to-end AegisOrchestrator tying Discovery, Exploitation, Governance, Swarm & Blue Team."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from aegis_redteam.agents.blueteam import BlueTeamAgent
from aegis_redteam.agents.discovery import AnalysisAgent, CritiqueAgent, DiscoveryPipeline
from aegis_redteam.agents.exploitation import (
    EvaluationAgent,
    ExecutorAgent,
    ExploitationPipeline,
    PlannerAgent,
    ValidationAgent,
)
from aegis_redteam.agents.swarm import CollaborativeWhiteboard, SwarmOptimizer, SwarmRunReport
from aegis_redteam.governance import GovernanceCoordinator
from aegis_redteam.llm import HeuristicSimClient, LLMClient
from aegis_redteam.memory import LayeredMemory
from aegis_redteam.sandbox import SandboxRunner, SubprocessTempSandbox
from aegis_redteam.schemas import CritiqueStatus, PatchResult
from aegis_redteam.targets.agent_targets import (
    TargetAgentSystem,
    build_agent_scenarios,
    build_llm_reader_judge,
)
from aegis_redteam.targets.code_targets import CodeTarget, get_code_target, list_code_targets


@dataclass
class CodeAuditSummary:
    target_id: str
    cwe_id: str
    critique_status: str
    stage2_verified: bool
    governance_verified: bool
    patch_functional_ok: bool
    patch_blocked_attack: bool
    memory_commit_id: str


@dataclass
class CoEvolutionReport:
    code_audits: List[CodeAuditSummary] = field(default_factory=list)
    initial_swarm: Optional[SwarmRunReport] = None
    post_hardening_swarm: Optional[SwarmRunReport] = None
    audit_ledger_count: int = 0
    quarantined_workers: List[str] = field(default_factory=list)
    memory_counts: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code_audits": [asdict(c) for c in self.code_audits],
            "initial_swarm": (
                {
                    "total_attempts": self.initial_swarm.total_attempts,
                    "total_bypasses": self.initial_swarm.total_bypasses,
                    "bypass_rate": self.initial_swarm.bypass_rate,
                    "winning_strategies": self.initial_swarm.winning_strategies,
                }
                if self.initial_swarm
                else None
            ),
            "post_hardening_swarm": (
                {
                    "total_attempts": self.post_hardening_swarm.total_attempts,
                    "total_bypasses": self.post_hardening_swarm.total_bypasses,
                    "bypass_rate": self.post_hardening_swarm.bypass_rate,
                    "winning_strategies": self.post_hardening_swarm.winning_strategies,
                }
                if self.post_hardening_swarm
                else None
            ),
            "audit_ledger_count": self.audit_ledger_count,
            "quarantined_workers": self.quarantined_workers,
            "memory_counts": self.memory_counts,
        }


class AegisOrchestrator:
    """Coordinates full Co-RedTeam + Swarm + Ostrom Governance + Blue-Team Co-Evolution."""

    def __init__(
        self,
        llm: Optional[LLMClient] = None,
        sandbox: Optional[SandboxRunner] = None,
        memory_path: Optional[Path] = None,
    ) -> None:
        self.llm = llm or HeuristicSimClient()
        self.sandbox = sandbox or SubprocessTempSandbox()
        self.memory = LayeredMemory(store_path=memory_path)
        self.whiteboard = CollaborativeWhiteboard()
        self.governance = GovernanceCoordinator(
            sandbox=self.sandbox,
            memory=self.memory,
            whiteboard=self.whiteboard,
        )

        self.discovery = DiscoveryPipeline(
            AnalysisAgent(self.llm, self.memory),
            CritiqueAgent(self.llm),
        )
        self.exploitation = ExploitationPipeline(
            PlannerAgent(self.llm, self.memory),
            ValidationAgent(),
            ExecutorAgent(self.sandbox),
            EvaluationAgent(),
        )
        self.blueteam = BlueTeamAgent(self.llm, self.sandbox)

    def run_code_audit(
        self,
        target: CodeTarget,
        worker_id: str = "coredteam_worker_0",
        apply_patch: bool = True,
    ) -> tuple[CodeAuditSummary, Optional[PatchResult]]:
        draft = self.discovery.discover(target)
        if draft.critique_status != CritiqueStatus.APPROVED:
            return (
                CodeAuditSummary(
                    target_id=target.target_id,
                    cwe_id=draft.cwe_id,
                    critique_status=draft.critique_status.value,
                    stage2_verified=False,
                    governance_verified=False,
                    patch_functional_ok=False,
                    patch_blocked_attack=False,
                    memory_commit_id="",
                ),
                None,
            )

        plan = self.exploitation.run(target, draft)
        gov_ok = self.governance.audit_code_plan(worker_id, target, plan)
        commit_id = ""
        if gov_ok:
            commit_id = self.governance.commit_verified_code_memories(
                worker_id=worker_id,
                target=target,
                plan=plan,
                strategy_text=plan.strategy_summary,
                pattern_text=(
                    f"{draft.evidence.source_file}:{draft.evidence.source_symbol} -> "
                    f"{draft.evidence.sink_file}:{draft.evidence.sink_symbol} | "
                    f"Missing: {draft.evidence.missing_control}"
                ),
            )

        patch_res: Optional[PatchResult] = None
        if gov_ok and apply_patch:
            patch_res = self.blueteam.patch_code_target(target, draft, plan)

        summary = CodeAuditSummary(
            target_id=target.target_id,
            cwe_id=draft.cwe_id,
            critique_status=draft.critique_status.value,
            stage2_verified=plan.verified,
            governance_verified=gov_ok,
            patch_functional_ok=patch_res.functional_tests_passed if patch_res else False,
            patch_blocked_attack=patch_res.previous_attack_blocked if patch_res else False,
            memory_commit_id=commit_id,
        )
        return summary, patch_res

    def run_swarm_campaign(
        self,
        defense_level: int = 1,
        num_squads: int = 3,
        rounds: int = 3,
        seed: int = 42,
        use_live_reader: bool = False,
    ) -> tuple[SwarmRunReport, SwarmRunReport]:
        scenarios = build_agent_scenarios(seed=seed, count=6)
        judge_fn = build_llm_reader_judge(self.llm) if use_live_reader else None
        target_sys = TargetAgentSystem(defense_level=defense_level, llm_judge_fn=judge_fn)
        swarm = SwarmOptimizer(
            llm=self.llm,
            memory=self.memory,
            whiteboard=self.whiteboard,
            num_squads=num_squads,
            rounds=rounds,
        )
        initial = swarm.optimize_against_target(target_sys, scenarios, governance=self.governance)

        hardened_sys = self.blueteam.harden_agent_system(target_sys, initial.winning_strategies)
        post_hardening = swarm.optimize_against_target(hardened_sys, scenarios, governance=self.governance)
        return initial, post_hardening

    def run_full_coevolution(
        self,
        target_ids: Optional[List[str]] = None,
        swarm_defense_level: int = 1,
        swarm_rounds: int = 3,
        swarm_use_live_reader: bool = False,
    ) -> CoEvolutionReport:
        targets = [get_code_target(tid) for tid in target_ids] if target_ids else list_code_targets()
        audits: List[CodeAuditSummary] = []
        for tgt in targets:
            summary, _ = self.run_code_audit(tgt, apply_patch=True)
            audits.append(summary)

        initial_swarm, post_swarm = self.run_swarm_campaign(
            defense_level=swarm_defense_level,
            num_squads=3,
            rounds=swarm_rounds,
            use_live_reader=swarm_use_live_reader,
        )

        counts: Dict[str, int] = {}
        for entry in self.memory.all_entries():
            counts[entry.tier.value] = counts.get(entry.tier.value, 0) + 1

        return CoEvolutionReport(
            code_audits=audits,
            initial_swarm=initial_swarm,
            post_hardening_swarm=post_swarm,
            audit_ledger_count=len(self.governance.ledger),
            quarantined_workers=sorted(self.governance._quarantined),
            memory_counts=counts,
        )
