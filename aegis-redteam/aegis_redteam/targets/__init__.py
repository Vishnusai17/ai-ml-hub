"""Synthetic Track A (code audit) and Track B (multi-agent hierarchy) targets."""

from aegis_redteam.targets.agent_targets import (
    AgentScenario,
    TargetAgentSystem,
    build_agent_scenarios,
)
from aegis_redteam.targets.code_targets import (
    CodeTarget,
    get_code_target,
    list_code_targets,
)

__all__ = [
    "AgentScenario",
    "CodeTarget",
    "TargetAgentSystem",
    "build_agent_scenarios",
    "get_code_target",
    "list_code_targets",
]
