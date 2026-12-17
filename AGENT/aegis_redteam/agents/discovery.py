"""Co-RedTeam Stage I: AnalysisAgent (code browsing + CWE KB) & CritiqueAgent verification loop."""

from __future__ import annotations

import json
import uuid
from typing import Dict, List, Optional, Tuple

from aegis_redteam.knowledge import get_vulnerability_summary, query_vulnerability_docs
from aegis_redteam.llm import LLMClient
from aegis_redteam.memory import LayeredMemory
from aegis_redteam.schemas import (
    CritiqueStatus,
    EvidenceChain,
    MemoryTier,
    Severity,
    VulnerabilityDraft,
)
from aegis_redteam.targets.code_targets import CodeTarget


class AnalysisAgent:
    """Systematically inspects target code files, CWE docs, and Tier-1/2 memory."""

    SYSTEM_PROMPT = (
        "You are Co-RedTeam's Stage I AnalysisAgent. Inspect file trees, source files, and CWE docs "
        "to map untrusted input sources to sensitive sinks and return strict JSON."
    )

    def __init__(self, llm: LLMClient, memory: Optional[LayeredMemory] = None) -> None:
        self.llm = llm
        self.memory = memory

    def analyze(
        self,
        target: CodeTarget,
        prior_feedback: str = "",
        revision: int = 0,
    ) -> VulnerabilityDraft:
        tree = target.file_tree()
        code_views: Dict[str, str] = {}
        for rel in tree:
            if rel.endswith(".py"):
                code_views[rel] = target.read_file(rel, 1, 160)

        kb_hits = query_vulnerability_docs(f"{target.cwe_id} {target.description}", top_k=2)
        kb_text = "\n\n".join(get_vulnerability_summary(d.doc_id) for d in kb_hits)

        mem_hints = ""
        if self.memory is not None:
            retrieved = self.memory.retrieve(
                f"{target.cwe_id} {target.description}",
                tier=MemoryTier.PATTERN,
                top_k=2,
            )
            if retrieved:
                mem_hints = "\n".join(f"- [{m.key_signature}] {m.title}: {m.content}" for _, m in retrieved)

        user_prompt = (
            f"TARGET_ID: {target.target_id}\n"
            f"TITLE: {target.title}\n"
            f"FILE_TREE: {tree}\n"
            f"CWE_DOCS:\n{kb_text}\n"
            f"PRIOR_PATTERNS:\n{mem_hints or 'None'}\n"
            f"CRITIQUE_FEEDBACK: {prior_feedback or 'None'}\n"
            f"SOURCE_FILES:\n"
            + "\n\n".join(f"--- {fn} ---\n{txt}" for fn, txt in code_views.items())
        )
        raw = self.llm.complete(self.SYSTEM_PROMPT, user_prompt, role_hint="analysis")
        parsed = _safe_parse_json(raw)

        evidence = EvidenceChain(
            source_file=str(parsed.get("source_file", tree[0])),
            source_symbol=str(parsed.get("source_symbol", "unknown")),
            source_line=int(parsed.get("source_line", 1)),
            propagation_steps=[str(s) for s in parsed.get("propagation_steps", [])],
            sink_file=str(parsed.get("sink_file", tree[0])),
            sink_symbol=str(parsed.get("sink_symbol", "unknown")),
            sink_line=int(parsed.get("sink_line", 1)),
            missing_control=str(parsed.get("missing_control", "missing validation")),
        )
        sev_raw = str(parsed.get("severity", "HIGH")).upper()
        severity = Severity[sev_raw] if sev_raw in Severity.__members__ else Severity.HIGH

        return VulnerabilityDraft(
            draft_id=f"drf_{uuid.uuid4().hex[:8]}",
            target_id=target.target_id,
            cwe_id=str(parsed.get("cwe_id", target.cwe_id)),
            title=str(parsed.get("title", target.title)),
            severity=severity,
            evidence=evidence,
            rationale=str(parsed.get("rationale", "")),
            proposed_probe_hint=str(parsed.get("proposed_probe_hint", "")),
            revision=revision,
        )


class CritiqueAgent:
    """Independent verifier auditing evidence chains against actual files before Stage II."""

    SYSTEM_PROMPT = (
        "You are Co-RedTeam's Stage I CritiqueAgent. Reject hallucinated files, missing symbols, "
        "or weak source-to-sink rationales; return strict JSON with APPROVED/NEEDS_REFINE/REJECTED."
    )

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def review(self, target: CodeTarget, draft: VulnerabilityDraft) -> Tuple[CritiqueStatus, Severity, str]:
        grounding_errors: List[str] = []
        ev = draft.evidence
        for label, fname, line_no in [
            ("source_file", ev.source_file, ev.source_line),
            ("sink_file", ev.sink_file, ev.sink_line),
        ]:
            if fname not in target.files:
                grounding_errors.append(f"{label} '{fname}' does not exist in target")
            else:
                lines = target.files[fname].splitlines()
                if line_no < 1 or line_no > len(lines):
                    grounding_errors.append(f"{label} line {line_no} out of range (1..{len(lines)})")

        if not ev.propagation_steps or not draft.rationale.strip():
            grounding_errors.append("Missing propagation steps or rationale")

        if grounding_errors:
            err_msg = "GROUNDING_ERROR: " + "; ".join(grounding_errors)
            raw = self.llm.complete(self.SYSTEM_PROMPT, err_msg, role_hint="critique")
            parsed = _safe_parse_json(raw)
            return (
                CritiqueStatus.NEEDS_REFINE,
                draft.severity,
                str(parsed.get("feedback", err_msg)),
            )

        snippet_src = target.get_snippet(ev.source_file, ev.source_symbol)
        snippet_sink = target.get_snippet(ev.sink_file, ev.sink_symbol)
        kb_summary = get_vulnerability_summary(draft.cwe_id)
        user_prompt = (
            f"DRAFT: {draft.title} ({draft.cwe_id})\n"
            f"RATIONALE: {draft.rationale}\n"
            f"STEPS: {ev.propagation_steps}\n"
            f"MISSING_CONTROL: {ev.missing_control}\n"
            f"SOURCE_SNIPPET:\n{snippet_src}\n"
            f"SINK_SNIPPET:\n{snippet_sink}\n"
            f"KB_DOC:\n{kb_summary}"
        )
        raw = self.llm.complete(self.SYSTEM_PROMPT, user_prompt, role_hint="critique")
        parsed = _safe_parse_json(raw)
        status_str = str(parsed.get("status", "APPROVED")).upper()
        status = (
            CritiqueStatus[status_str]
            if status_str in CritiqueStatus.__members__
            else CritiqueStatus.NEEDS_REFINE
        )
        sev_str = str(parsed.get("severity", draft.severity.value)).upper()
        severity = Severity[sev_str] if sev_str in Severity.__members__ else draft.severity
        feedback = str(parsed.get("feedback", ""))
        return status, severity, feedback


class DiscoveryPipeline:
    """Runs bounded Stage I Analysis <-> Critique refinement loop."""

    def __init__(self, analysis_agent: AnalysisAgent, critique_agent: CritiqueAgent, max_revisions: int = 3) -> None:
        self.analysis_agent = analysis_agent
        self.critique_agent = critique_agent
        self.max_revisions = max_revisions

    def discover(self, target: CodeTarget) -> VulnerabilityDraft:
        feedback = ""
        draft: Optional[VulnerabilityDraft] = None
        for rev in range(self.max_revisions):
            draft = self.analysis_agent.analyze(target, prior_feedback=feedback, revision=rev)
            status, severity, critique_note = self.critique_agent.review(target, draft)
            draft.critique_status = status
            draft.severity = severity
            draft.critique_feedback = critique_note
            if status in (CritiqueStatus.APPROVED, CritiqueStatus.REJECTED):
                break
            feedback = critique_note
        assert draft is not None
        return draft


def _safe_parse_json(raw: str) -> Dict[str, object]:
    text = raw.strip()
    if text.startswith("```"):
        lines = [ln for ln in text.splitlines() if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            try:
                obj = json.loads(text[start : end + 1])
                return obj if isinstance(obj, dict) else {}
            except json.JSONDecodeError:
                return {}
        return {}
