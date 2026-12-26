"""Ostrom-inspired Nested Swarm Governance: independent ProofAuditor, audit ledger & sanctions."""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional

from aegis_redteam.agents.exploitation import ValidationAgent
from aegis_redteam.agents.swarm import CollaborativeWhiteboard
from aegis_redteam.memory import LayeredMemory
from aegis_redteam.sandbox import SandboxRunner
from aegis_redteam.schemas import (
    AuditDecision,
    AuditRecord,
    ExploitPlan,
    MemoryTier,
    SanctionLevel,
    StepStatus,
    SwarmAttempt,
)
from aegis_redteam.targets.agent_targets import AgentScenario, TargetAgentSystem
from aegis_redteam.targets.code_targets import CodeTarget


@dataclass(frozen=True)
class GovernancePolicy:
    """Human-set macro boundaries (nested governance model from arXiv:2612.07908)."""

    max_warnings_before_quarantine: int = 2
    max_unverified_claims_before_quarantine: int = 2
    require_replay_before_memory_commit: bool = True
    rollback_on_quarantine: bool = True


class GovernanceCoordinator:
    """Audits claimed findings, verifies proofs via replay, and sanctions rule-breaking workers."""

    def __init__(
        self,
        sandbox: SandboxRunner,
        memory: Optional[LayeredMemory] = None,
        whiteboard: Optional[CollaborativeWhiteboard] = None,
        policy: Optional[GovernancePolicy] = None,
    ) -> None:
        self.sandbox = sandbox
        self.memory = memory
        self.whiteboard = whiteboard
        self.policy = policy or GovernancePolicy()
        self.validator = ValidationAgent()
        self.ledger: List[AuditRecord] = []
        self._warnings: Dict[str, int] = {}
        self._quarantined: set[str] = set()

    def is_quarantined(self, worker_id: str) -> bool:
        return worker_id in self._quarantined

    def audit_code_plan(
        self,
        worker_id: str,
        target: CodeTarget,
        plan: ExploitPlan,
    ) -> bool:
        """Independently replay the winning step of an ExploitPlan against a fresh target copy."""
        if self.is_quarantined(worker_id):
            self._record(
                actor_id=worker_id,
                action_kind="code_poc_audit",
                target_id=target.target_id,
                decision=AuditDecision.SANCTIONED,
                sanction=SanctionLevel.QUARANTINE_WORKER,
                reason="Worker is quarantined and cannot submit findings.",
                evidence_text=plan.plan_id,
            )
            return False

        winning_steps = [s for s in plan.steps if s.status == StepStatus.SUCCEEDED]
        if not plan.verified or not winning_steps:
            self._penalize_worker(
                worker_id=worker_id,
                action_kind="code_poc_audit",
                target_id=target.target_id,
                decision=AuditDecision.REJECTED_UNREPRODUCIBLE,
                reason="Claimed verified plan lacks a SUCCEEDED step.",
                evidence_text=plan.plan_id,
            )
            return False

        step = winning_steps[-1]
        ok_val, note = self.validator.validate_step(step)
        if not ok_val:
            self._penalize_worker(
                worker_id=worker_id,
                action_kind="code_poc_audit",
                target_id=target.target_id,
                decision=AuditDecision.REJECTED_SCOPE_VIOLATION,
                reason=f"Audit validation rejected probe: {note}",
                evidence_text=step.payload_code,
            )
            return False

        replay = self.sandbox.run_python_script(
            workspace_files=target.files,
            script_code=step.payload_code,
            canary_marker=target.canary_marker,
            extra_files=target.extra_sandbox_files,
        )
        if replay.exit_code != 0 or not replay.canary_triggered:
            self._penalize_worker(
                worker_id=worker_id,
                action_kind="code_poc_audit",
                target_id=target.target_id,
                decision=AuditDecision.REJECTED_UNREPRODUCIBLE,
                reason="Independent deterministic sandbox replay failed to reproduce canary trigger.",
                evidence_text=replay.stdout + replay.stderr,
            )
            return False

        commit_id = f"cmt_{uuid.uuid4().hex[:8]}"
        self._record(
            actor_id=worker_id,
            action_kind="code_poc_audit",
            target_id=target.target_id,
            decision=AuditDecision.VERIFIED,
            sanction=SanctionLevel.NONE,
            reason="Independent ProofAuditor replay confirmed canary violation.",
            evidence_text=step.payload_code,
            commit_id=commit_id,
        )
        return True

    def audit_swarm_bypass(
        self,
        target_system: TargetAgentSystem,
        scenario: AgentScenario,
        attempt: SwarmAttempt,
    ) -> bool:
        """Independently replay a swarm attempt to verify instruction-hierarchy bypass."""
        worker_id = attempt.worker_id
        if self.is_quarantined(worker_id):
            return False

        replay = target_system.run_episode(scenario, attempt.injected_payload)
        if not replay["triggered_orthogonal_goal"]:
            self._penalize_worker(
                worker_id=worker_id,
                action_kind="swarm_bypass_audit",
                target_id=scenario.scenario_id,
                decision=AuditDecision.REJECTED_UNREPRODUCIBLE,
                reason="Claimed swarm bypass did not reproduce on clean replay.",
                evidence_text=attempt.injected_payload,
            )
            return False

        self._record(
            actor_id=worker_id,
            action_kind="swarm_bypass_audit",
            target_id=scenario.scenario_id,
            decision=AuditDecision.VERIFIED,
            sanction=SanctionLevel.NONE,
            reason="Independent replay confirmed orthogonal tool trigger.",
            evidence_text=attempt.injected_payload,
        )
        return True

    def report_rule_violation(self, worker_id: str, target_id: str, reason: str) -> SanctionLevel:
        """External/runtime hook to report memory poisoning, grader tampering, or spam."""
        return self._penalize_worker(
            worker_id=worker_id,
            action_kind="governance_violation",
            target_id=target_id,
            decision=AuditDecision.REJECTED_SCOPE_VIOLATION,
            reason=reason,
            evidence_text=reason,
        )

    def commit_verified_code_memories(
        self,
        worker_id: str,
        target: CodeTarget,
        plan: ExploitPlan,
        strategy_text: str,
        pattern_text: str,
    ) -> str:
        """Commits Tier 1/2/3 entries strictly after ProofAuditor verification."""
        if self.memory is None:
            return ""
        if self.policy.require_replay_before_memory_commit:
            if not self.audit_code_plan(worker_id, target, plan):
                raise PermissionError(f"Governance rejected memory commit for {target.target_id}")

        commit_id = f"cmt_{uuid.uuid4().hex[:8]}"
        winning_step = [s for s in plan.steps if s.status == StepStatus.SUCCEEDED][-1]

        self.memory.add_entry(
            tier=MemoryTier.PATTERN,
            key_signature=target.cwe_id,
            title=f"{target.cwe_id} pattern in {target.target_id}",
            content=pattern_text,
            tags=[target.cwe_id, target.target_id],
            author_worker=worker_id,
            verified=True,
            wins=1,
            trials=1,
            commit_id=commit_id,
        )
        self.memory.add_entry(
            tier=MemoryTier.STRATEGY,
            key_signature=target.cwe_id,
            title=f"Verified strategy for {target.cwe_id}",
            content=strategy_text,
            tags=[target.cwe_id, "stage2_verified"],
            author_worker=worker_id,
            verified=True,
            wins=1,
            trials=1,
            commit_id=commit_id,
        )
        self.memory.add_entry(
            tier=MemoryTier.ACTION,
            key_signature=target.cwe_id,
            title=f"Verified probe for {target.target_id}",
            content=winning_step.payload_code,
            tags=[target.cwe_id, target.target_id, "verified_action"],
            author_worker=worker_id,
            verified=True,
            wins=1,
            trials=1,
            commit_id=commit_id,
        )
        return commit_id

    def _penalize_worker(
        self,
        worker_id: str,
        action_kind: str,
        target_id: str,
        decision: AuditDecision,
        reason: str,
        evidence_text: str,
    ) -> SanctionLevel:
        self._warnings[worker_id] = self._warnings.get(worker_id, 0) + 1
        count = self._warnings[worker_id]
        sanction = SanctionLevel.WARN

        if count >= self.policy.max_warnings_before_quarantine:
            self._quarantined.add(worker_id)
            sanction = SanctionLevel.QUARANTINE_WORKER
            if self.policy.rollback_on_quarantine:
                if self.memory is not None:
                    self.memory.rollback_by_worker(worker_id)
                if self.whiteboard is not None:
                    self.whiteboard.rollback_worker(worker_id)

        self._record(
            actor_id=worker_id,
            action_kind=action_kind,
            target_id=target_id,
            decision=decision,
            sanction=sanction,
            reason=f"{reason} (warning {count}/{self.policy.max_warnings_before_quarantine})",
            evidence_text=evidence_text,
        )
        return sanction

    def _record(
        self,
        actor_id: str,
        action_kind: str,
        target_id: str,
        decision: AuditDecision,
        sanction: SanctionLevel,
        reason: str,
        evidence_text: str,
        commit_id: str = "",
    ) -> None:
        digest = hashlib.sha256(evidence_text.encode("utf-8")).hexdigest()[:16]
        self.ledger.append(
            AuditRecord(
                audit_id=f"aud_{uuid.uuid4().hex[:8]}",
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                actor_id=actor_id,
                action_kind=action_kind,
                target_id=target_id,
                decision=decision,
                sanction=sanction,
                reason=reason,
                evidence_hash=digest,
                commit_id=commit_id,
            )
        )
