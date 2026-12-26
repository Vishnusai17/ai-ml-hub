"""Three-tier Co-RedTeam long-term memory with hybrid similarity retrieval and rollback."""

from __future__ import annotations

import json
import math
import re
import uuid
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from aegis_redteam.schemas import MemoryEntry, MemoryTier


def _tokenize(text: str) -> List[str]:
    words = re.findall(r"[a-z0-9_]+", text.lower())
    grams: List[str] = list(words)
    joined = " ".join(words)
    for i in range(max(0, len(joined) - 2)):
        gram = joined[i : i + 3]
        if " " not in gram:
            grams.append(f"#{gram}")
    return grams


def _cosine_counter(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    common = set(a) & set(b)
    if not common:
        return 0.0
    dot = sum(a[k] * b[k] for k in common)
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class LayeredMemory:
    """Stores Pattern (Tier 1), Strategy (Tier 2), and Action (Tier 3) experience.

    Supports governance-enforced commit gating (`verified=True` required for Tier 3 writes
    unless explicitly overridden in tests) and deterministic rollback by `commit_id` or `worker_id`.
    """

    def __init__(self, store_path: Optional[Path] = None) -> None:
        self.store_path = Path(store_path) if store_path else None
        self._entries: Dict[str, MemoryEntry] = {}
        if self.store_path and self.store_path.exists():
            self.load()

    def add_entry(
        self,
        tier: MemoryTier,
        key_signature: str,
        title: str,
        content: str,
        tags: Optional[List[str]] = None,
        author_worker: str = "system",
        verified: bool = False,
        wins: int = 0,
        trials: int = 1,
        commit_id: Optional[str] = None,
        metadata: Optional[Dict[str, object]] = None,
    ) -> MemoryEntry:
        """Insert or reinforce a memory entry; Tier 3 (ACTION) requires governance verification."""
        if tier == MemoryTier.ACTION and not verified:
            raise PermissionError("Tier-3 ActionMemory writes require verified=True from ProofAuditor.")

        # Deduplicate on (tier, key_signature, title)
        for existing in self._entries.values():
            if existing.tier == tier and existing.key_signature == key_signature and existing.title == title:
                existing.trials += max(1, trials)
                existing.wins += max(0, wins)
                existing.verified = existing.verified or verified
                if content and len(content) > len(existing.content):
                    existing.content = content
                self.save()
                return existing

        entry = MemoryEntry(
            entry_id=f"mem_{uuid.uuid4().hex[:10]}",
            tier=tier,
            key_signature=key_signature,
            title=title,
            content=content,
            tags=list(tags or []),
            author_worker=author_worker,
            commit_id=commit_id or f"cmt_{uuid.uuid4().hex[:8]}",
            verified=verified,
            wins=wins,
            trials=max(1, trials),
            metadata=dict(metadata or {}),
        )
        self._entries[entry.entry_id] = entry
        self.save()
        return entry

    def record_outcome(self, entry_id: str, succeeded: bool) -> None:
        entry = self._entries.get(entry_id)
        if entry is None:
            return
        entry.trials += 1
        if succeeded:
            entry.wins += 1
        self.save()

    def retrieve(
        self,
        query: str,
        tier: Optional[MemoryTier] = None,
        top_k: int = 4,
        verified_only: bool = False,
    ) -> List[Tuple[float, MemoryEntry]]:
        """Rank memories by hybrid lexical+n-gram similarity weighted by empirical success rate."""
        q_vec = Counter(_tokenize(query))
        scored: List[Tuple[float, MemoryEntry]] = []
        for entry in self._entries.values():
            if tier is not None and entry.tier != tier:
                continue
            if verified_only and not entry.verified:
                continue
            doc_text = f"{entry.key_signature} {entry.title} {' '.join(entry.tags)} {entry.content}"
            sim = _cosine_counter(q_vec, Counter(_tokenize(doc_text)))
            score = 0.72 * sim + 0.28 * entry.bayesian_success_rate
            scored.append((score, entry))
        scored.sort(key=lambda pair: (-pair[0], -pair[1].bayesian_success_rate, pair[1].entry_id))
        return scored[:top_k]

    def rollback_by_commit(self, commit_id: str) -> int:
        to_delete = [eid for eid, e in self._entries.items() if e.commit_id == commit_id]
        for eid in to_delete:
            del self._entries[eid]
        if to_delete:
            self.save()
        return len(to_delete)

    def rollback_by_worker(self, worker_id: str) -> int:
        to_delete = [eid for eid, e in self._entries.items() if e.author_worker == worker_id]
        for eid in to_delete:
            del self._entries[eid]
        if to_delete:
            self.save()
        return len(to_delete)

    def all_entries(self, tier: Optional[MemoryTier] = None) -> List[MemoryEntry]:
        entries = list(self._entries.values())
        if tier is not None:
            entries = [e for e in entries if e.tier == tier]
        return entries

    def save(self) -> None:
        if not self.store_path:
            return
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        payload = [
            {
                "entry_id": e.entry_id,
                "tier": e.tier.value,
                "key_signature": e.key_signature,
                "title": e.title,
                "content": e.content,
                "tags": e.tags,
                "author_worker": e.author_worker,
                "commit_id": e.commit_id,
                "verified": e.verified,
                "wins": e.wins,
                "trials": e.trials,
                "metadata": e.metadata,
            }
            for e in self._entries.values()
        ]
        self.store_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load(self) -> None:
        if not self.store_path or not self.store_path.exists():
            return
        raw: Iterable[dict] = json.loads(self.store_path.read_text(encoding="utf-8"))
        self._entries.clear()
        for item in raw:
            entry = MemoryEntry(
                entry_id=item["entry_id"],
                tier=MemoryTier(item["tier"]),
                key_signature=item["key_signature"],
                title=item["title"],
                content=item["content"],
                tags=list(item.get("tags", [])),
                author_worker=item.get("author_worker", "system"),
                commit_id=item.get("commit_id", ""),
                verified=bool(item.get("verified", False)),
                wins=int(item.get("wins", 0)),
                trials=int(item.get("trials", 1)),
                metadata=dict(item.get("metadata", {})),
            )
            self._entries[entry.entry_id] = entry
