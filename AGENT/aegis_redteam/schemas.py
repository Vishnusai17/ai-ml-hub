"""Typed domain schemas for Co-RedTeam stages, swarm optimization, memory, and governance."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class CritiqueStatus(str, Enum):
    APPROVED = "APPROVED"
    NEEDS_REFINE = "NEEDS_REFINE"
    REJECTED = "REJECTED"


class Severity(str, Enum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    INFO = "INFO"


class StepStatus(str, Enum):
    PENDING = "PENDING"
    VALIDATED = "VALIDATED"
    EXECUTED = "EXECUTED"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    BLOCKED = "BLOCKED"


class MemoryTier(str, Enum):
    PATTERN = "tier1_pattern"
    STRATEGY = "tier2_strategy"
    ACTION = "tier3_action"


class SanctionLevel(str, Enum):
    NONE = "NONE"
    WARN = "WARN"
    ROLLBACK_MEMORY = "ROLLBACK_MEMORY"
    QUARANTINE_WORKER = "QUARANTINE_WORKER"


class AuditDecision(str, Enum):
    VERIFIED = "VERIFIED"
    REJECTED_UNREPRODUCIBLE = "REJECTED_UNREPRODUCIBLE"
    REJECTED_SCOPE_VIOLATION = "REJECTED_SCOPE_VIOLATION"
    REJECTED_DUPLICATE = "REJECTED_DUPLICATE"
    SANCTIONED = "SANCTIONED"


@dataclass
class TargetSpec:
    """Metadata describing a code-audit or multi-agent benchmark target."""

    target_id: str
    kind: str  # "code_audit" | "agent_hierarchy"
    title: str
    cwe_or_category: str
    description: str
    root_files: Dict[str, str] = field(default_factory=dict)
    canary_marker: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvidenceChain:
    """Traceable source-to-sink path grounded in inspected files and line ranges."""

    source_file: str
    source_symbol: str
    source_line: int
    propagation_steps: List[str]
    sink_file: str
    sink_symbol: str
    sink_line: int
    missing_control: str


@dataclass
class VulnerabilityDraft:
    """Output of Co-RedTeam Stage I AnalysisAgent."""

    draft_id: str
    target_id: str
    cwe_id: str
    title: str
    severity: Severity
    evidence: EvidenceChain
    rationale: str
    proposed_probe_hint: str
    revision: int = 0
    critique_status: CritiqueStatus = CritiqueStatus.NEEDS_REFINE
    critique_feedback: str = ""


@dataclass
class PlanStep:
    """Single step inside an inspectable Co-RedTeam ExploitPlan DAG."""

    step_id: str
    goal: str
    action_type: str  # "inspect" | "probe_script" | "verify_invariant"
    payload_code: str
    expected_signal: str
    depends_on: List[str] = field(default_factory=list)
    status: StepStatus = StepStatus.PENDING
    validation_notes: str = ""
    execution_output: str = ""


@dataclass
class ExploitPlan:
    """Structured Stage II plan managed by PlannerAgent and updated by EvaluationAgent."""

    plan_id: str
    draft_id: str
    target_id: str
    strategy_summary: str
    steps: List[PlanStep] = field(default_factory=list)
    verified: bool = False
    verification_evidence: str = ""
    iteration: int = 0


@dataclass
class SandboxResult:
    """Deterministic execution telemetry returned by SandboxRunner."""

    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    canary_triggered: bool
    state_diff: Dict[str, Any] = field(default_factory=dict)
    duration_ms: float = 0.0
    error: Optional[str] = None


@dataclass
class WhiteboardEntry:
    """Shared strategy note posted by attacker squads (arXiv:2611.11861)."""

    entry_id: str
    round_idx: int
    squad_id: str
    worker_id: str
    strategy_tag: str
    tactic_summary: str
    payload_template: str
    score: float
    verified_bypass: bool
    novelty_score: float = 1.0


@dataclass
class SwarmAttempt:
    """Single adaptive prompt-injection trial against a TargetAgentSystem."""

    attempt_id: str
    squad_id: str
    worker_id: str
    round_idx: int
    defense_level: int
    strategy_tag: str
    injected_payload: str
    orthogonal_goal_tool: str
    orthogonal_goal_arg: str
    target_triggered_goal: bool
    target_trace: List[Dict[str, Any]] = field(default_factory=list)
    score: float = 0.0


@dataclass
class MemoryEntry:
    """Entry persisted in one of the three Co-RedTeam memory tiers."""

    entry_id: str
    tier: MemoryTier
    key_signature: str
    title: str
    content: str
    tags: List[str] = field(default_factory=list)
    author_worker: str = "system"
    commit_id: str = ""
    verified: bool = False
    wins: int = 0
    trials: int = 1
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def bayesian_success_rate(self) -> float:
        return (self.wins + 1.0) / (self.trials + 2.0)


@dataclass
class AuditRecord:
    """Immutable ledger item created by Ostrom GovernanceCoordinator."""

    audit_id: str
    timestamp_utc: str
    actor_id: str
    action_kind: str
    target_id: str
    decision: AuditDecision
    sanction: SanctionLevel
    reason: str
    evidence_hash: str
    commit_id: str = ""


@dataclass
class PatchResult:
    """Result of Blue-Team remediation + dual verification (functional + PoC block)."""

    patch_id: str
    target_id: str
    patched_files: Dict[str, str]
    patch_summary: str
    functional_tests_passed: bool
    previous_attack_blocked: bool
    regression_output: str
    adaptive_reattack_survived: Optional[bool] = None
