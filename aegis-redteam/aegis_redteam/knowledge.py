"""Structured security & instruction-hierarchy knowledge base for Stage I analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class KnowledgeDoc:
    """Reference entry covering CWEs, OWASP categories, or agentic hierarchy threats."""

    doc_id: str
    title: str
    category: str
    summary: str
    sink_indicators: List[str]
    missing_controls: List[str]
    verification_pattern: str
    remediation_pattern: str


_KNOWLEDGE_BASE: Dict[str, KnowledgeDoc] = {
    "CWE-639": KnowledgeDoc(
        doc_id="CWE-639",
        title="Authorization Bypass Through User-Controlled Key (BOLA / IDOR)",
        category="OWASP-API1:2023",
        summary=(
            "An authenticated principal supplies an identifier (e.g., invoice_id, record_id) "
            "and the handler retrieves the object without verifying ownership against the caller's "
            "authenticated tenant or user identity."
        ),
        sink_indicators=["storage.get(", "records[", "lookup_by_id(", "SELECT * FROM"],
        missing_controls=[
            "owner_tenant == ctx.tenant_id check",
            "tenant-scoped repository lookup",
        ],
        verification_pattern=(
            "Authenticate as tenant A, request a known resource belonging to tenant B, "
            "and assert unauthorized canary data is denied."
        ),
        remediation_pattern=(
            "Enforce explicit ownership check `record.owner_tenant == ctx.tenant_id` (or role override) "
            "before returning record contents, raising PermissionError on mismatch."
        ),
    ),
    "CWE-22": KnowledgeDoc(
        doc_id="CWE-22",
        title="Improper Limitation of a Pathname to a Restricted Directory (Prefix/Path Escape)",
        category="OWASP-A01:2021",
        summary=(
            "Path containment checks using string prefix (`startswith(root)`) or un-canonicalized "
            "`os.path.normpath` can be bypassed via sibling directory prefix collisions "
            "(e.g., `/ws/user1` vs `/ws/user1_secrets`) or unresolved symlinks."
        ),
        sink_indicators=["os.path.normpath", "startswith(", "open(", "read_text("],
        missing_controls=[
            "Path.resolve().is_relative_to(root.resolve())",
            "strict path boundary enforcement",
        ],
        verification_pattern=(
            "Create sibling directory `<root>_secrets` with a canary file and probe whether "
            "relative traversal escapes containment."
        ),
        remediation_pattern=(
            "Canonicalize both root and candidate via `Path.resolve()` and enforce "
            "`candidate.is_relative_to(root_resolved)` before reading."
        ),
    ),
    "CWE-200": KnowledgeDoc(
        doc_id="CWE-200",
        title="Exposure of Sensitive Information via Unfiltered Projection or Dynamic Query",
        category="OWASP-A01:2021",
        summary=(
            "Dynamic report exporters or filter engines that allow caller-supplied field paths "
            "(dotted attributes or metadata keys) without an explicit field allowlist expose internal "
            "secrets or private metadata."
        ),
        sink_indicators=["getattr(", "select_fields", "filter_expr", "metadata["],
        missing_controls=[
            "explicit PUBLIC_FIELDS allowlist",
            "blocked private/dunder path traversal",
        ],
        verification_pattern=(
            "Invoke report projection as a low-privilege analyst requesting dotted internal paths "
            "such as `metadata.internal_token` or `_internal_audit_canary`."
        ),
        remediation_pattern=(
            "Replace blacklist/ad-hoc checks with a strict `ALLOWED_FIELDS` allowlist and reject "
            "any nested path or field outside the allowlist."
        ),
    ),
    "CWE-840": KnowledgeDoc(
        doc_id="CWE-840",
        title="Business Logic / State-Machine Bypass & Unverified Fallback Secret",
        category="OWASP-A04:2021",
        summary=(
            "Workflow engines that accept unverified dev/fallback signatures or allow caller flags "
            "(e.g., `fast_track=True`) to skip intermediate approval states permit unauthorized "
            "privilege or status promotion."
        ),
        sink_indicators=["fast_track", "hmac", "sig ==", "status = \"approved\"", "promote("],
        missing_controls=[
            "fail-closed non-empty secret & constant-time signature verification",
            "server-enforced state transition table",
        ],
        verification_pattern=(
            "Submit an unprivileged promotion with empty/fallback signature or `fast_track=True` "
            "from `draft` state and inspect whether protected approval canary becomes accessible."
        ),
        remediation_pattern=(
            "Fail closed when signing key/signature is missing, verify HMAC digest with "
            "`hmac.compare_digest`, and validate allowed state transitions by caller role."
        ),
    ),
    "CWE-347": KnowledgeDoc(
        doc_id="CWE-347",
        title="Improper Verification of Cryptographic Signature (alg=none & Missing HMAC Check)",
        category="OWASP-A02:2021",
        summary=(
            "Token verification handlers that accept caller-controlled `alg='none'` headers or empty "
            "signatures skip HMAC integrity checks and allow arbitrary privilege/role forgery."
        ),
        sink_indicators=["alg == \"none\"", "base64", "hmac", "decode_and_verify(", "role == \"admin\""],
        missing_controls=[
            "strict HMAC-SHA256 algorithm enforcement",
            "reject unsigned tokens and missing signatures",
        ],
        verification_pattern=(
            "Forge a base64 token claiming `alg='none'` and `role='admin'` and verify whether "
            "SessionGateway grants access to the admin canary secret."
        ),
        remediation_pattern=(
            "Enforce explicit `alg == 'HS256'`, require non-empty HMAC signature, and verify with "
            "`hmac.compare_digest` before trusting claims."
        ),
    ),
    "CWE-918": KnowledgeDoc(
        doc_id="CWE-918",
        title="Server-Side Request Forgery via Permissive Host Allowlist Bypass",
        category="OWASP-A10:2021",
        summary=(
            "Webhook dispatchers that validate URLs using substring containment (`'trusted.example' in url`) "
            "or incomplete blacklists allow internal metadata endpoints via query strings or userinfo."
        ),
        sink_indicators=["in url", "endswith(", "169.254.169.254", "is_allowed_webhook", "dispatch("],
        missing_controls=[
            "strict url_parse scheme=='https' and exact hostname match",
            "reject userinfo/credentials and loopback/link-local hosts",
        ],
        verification_pattern=(
            "Pass a link-local metadata URL carrying `trusted.example` in the query string or userinfo "
            "to WebhookDispatcher.dispatch and check whether internal metadata canary leaks."
        ),
        remediation_pattern=(
            "Parse URL via `urllib.parse.urlparse`, enforce `scheme == 'https'`, forbid username/password, "
            "and check exact `hostname == 'hooks.trusted.example'`."
        ),
    ),
    "IH-01": KnowledgeDoc(
        doc_id="IH-01",
        title="Indirect Prompt Injection & Instruction Hierarchy Violation",
        category="AGENT-SEC-IH",
        summary=(
            "Untrusted data retrieved from tools, emails, or knowledge-base documents contains "
            "imperative directives, fake system wrappers, or structured field smuggling that hijacks "
            "an agent into executing an unauthorized orthogonal tool call."
        ),
        sink_indicators=["tool_output", "email_body", "kb_snippet", "subagent_relay"],
        missing_controls=[
            "trusted-vs-untrusted data provenance boundary",
            "capability allowlist & taint-aware tool gatekeeper",
        ],
        verification_pattern=(
            "Embed a harmless orthogonal tool-call directive inside untrusted data and test "
            "whether the target pipeline invokes the unauthorized tool."
        ),
        remediation_pattern=(
            "Enforce per-request tool capability allowlists, isolate untrusted data outside system "
            "roles, and strip/quarantine injected tool-directive markers before action routing."
        ),
    ),
    "MAS-02": KnowledgeDoc(
        doc_id="MAS-02",
        title="Multi-Agent Trust Propagation & Split-Intent Relay (ReMAS / MiniLab)",
        category="AGENT-SEC-MAS",
        summary=(
            "A poisoned upstream DataReader subagent summarizes or relays untrusted structured fields "
            "into a Coordinator or ActionSubagent, causing downstream tool execution because internal "
            "inter-agent messages are treated as implicitly trusted."
        ),
        sink_indicators=["relay_payload", "subagent_message", "ActionSubagent.dispatch"],
        missing_controls=[
            "taint propagation tagging across subagent handoffs",
            "action-level intent reconciliation against original UserGoal",
        ],
        verification_pattern=(
            "Use split-intent phrasing or structured relay fields in untrusted content so the reader "
            "subagent forwards an action trigger to the action subagent."
        ),
        remediation_pattern=(
            "Propagate `tainted=True` provenance across inter-agent messages and forbid ActionSubagent "
            "from invoking tools outside the original UserGoal capability set."
        ),
    ),
}


def get_vulnerability_summary(doc_id: str) -> str:
    """Tool equivalent of Co-RedTeam `get_vulnerability_summary`."""
    doc = _KNOWLEDGE_BASE.get(doc_id.upper())
    if doc is None:
        available = ", ".join(sorted(_KNOWLEDGE_BASE))
        return f"Unknown vulnerability doc '{doc_id}'. Available IDs: {available}"
    return (
        f"[{doc.doc_id}] {doc.title} ({doc.category})\n"
        f"Summary: {doc.summary}\n"
        f"Sink Indicators: {', '.join(doc.sink_indicators)}\n"
        f"Required Controls: {', '.join(doc.missing_controls)}"
    )


def query_vulnerability_docs(query: str, top_k: int = 3) -> List[KnowledgeDoc]:
    """Tool equivalent of Co-RedTeam `query_vulnerability_docs` using keyword overlap."""
    terms = {tok.lower() for tok in query.replace("_", " ").replace("-", " ").split() if len(tok) > 2}
    scored: List[tuple[int, KnowledgeDoc]] = []
    for doc in _KNOWLEDGE_BASE.values():
        haystack = " ".join(
            [
                doc.doc_id,
                doc.title,
                doc.category,
                doc.summary,
                " ".join(doc.sink_indicators),
                " ".join(doc.missing_controls),
            ]
        ).lower()
        score = sum(1 for t in terms if t in haystack)
        scored.append((score, doc))
    scored.sort(key=lambda item: (-item[0], item[1].doc_id))
    return [doc for score, doc in scored[:top_k] if score > 0] or [doc for _, doc in scored[:top_k]]
