"""Consolidation controller (gated by GROUNDCORTEX_CONTROLLER__ENABLED, default false).

Decides, per consolidation run, WHICH experiences are trained into the new
adapter (routing + prioritisation). It combines:

* SURPRISE - computed locally: the served model's mean token negative
  log-likelihood on each experience's held-out validation answer;
* USAGE - per-chunk retrieval signals read over HTTP from the fast store's
  ``signals.json`` feed (signals-v1), attributed to experiences through a
  replica of the fast store's search chunker (each experience inherits the
  usage of its home chunk, the first chunk that contains it);
* CHURN - measured locally per fact from GroundCortex's own ingestion
  history: uid age (maturation) and in-place edits (volatility).

This module is the only place in GroundCortex that knows about the fast store.
It owns, privately: the shared chunk-identity constants (reference document and
fingerprint), the replica chunker, the fingerprint gate, the tolerant feed
client, the experience -> chunk attribution and the routing / priority policy.
The rest of GroundCortex never imports it: ``consolidator.run_consolidation``
imports it lazily, only when the controller is enabled, and plugs it in as the
run's training-scope strategy (the single seam).

Ephemeral by design: replica chunks and the experience -> chunk mapping are
recomputed in memory on every run, used to attribute usage, then discarded.
They are never written to the database. Only decisions persist
(``experience_control``).

A missing, unreachable, stale or fingerprint-mismatched feed is a valid state:
usage is treated as absent and the run proceeds on surprise alone. Nothing in
here may fail a consolidation; unexpected errors fall back to the default scope.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Callable
from urllib.parse import quote

from groundcortex.identity import canonicalize, chunk_uid
from groundcortex.ingestion.file_adapter import split_sections_with_body
from groundcortex.pipeline.generator import ExampleGenerator
from groundcortex.pipeline.models import Experience
from groundcortex.pipeline.scope import ScopeStrategy

if TYPE_CHECKING:
    from groundcortex.buffer.db import Database
    from groundcortex.config import ControllerConfig, GroundCortexConfig

logger = logging.getLogger(__name__)

__all__ = [
    "canonicalize", "chunk_uid", "REFERENCE_DOCUMENT", "chunk_fingerprint",
    "replica_chunks", "replica_fingerprint", "fetch_feed", "attribute_usage",
    "home_chunk_usage", "slot_edit_times", "probe_surprise", "HeuristicPolicy",
    "ControllerScope", "abstract",
]

SCHEMA_VERSION = "signals-v1"
FEED_FILENAME = "signals.json"


# ══════════════════════════════════════════════════════════════════════════════
# Shared constants: (1) canonicalize, (2) chunk_uid -> groundcortex.identity
# (3) reference document, (4) chunk fingerprint
# ══════════════════════════════════════════════════════════════════════════════

def _build_reference_document() -> str:
    # Built from escape sequences on purpose: the CRLF and the composed (U+00E9)
    # vs decomposed (U+0065 U+0301) accents must survive editors and checkouts.
    base = (
        "# Reference Document\n"
        + "\n"
        + "Fixed document for the chunk fingerprint. Do not modify.\r\n"  # CRLF on purpose
        + "\n"
        + "## Caf" + chr(0x00E9) + " Section\n"  # composed e-acute (NFC)
        + "\n"
        + "The quick brown fox jumps over the lazy dog. Pack my box with five dozen liquor jugs.\n"
        + "\n"
        + "## Cafe" + chr(0x0301) + " Section\n"  # e + combining acute (NFD)
        + "\n"
        + "Sphinx of black quartz, judge my vow. How vexingly quick daft zebras jump.\n"
        + "\n"
        + "### Subsection\n"
        + "\n"
        + "The five boxing wizards jump quickly. Jackdaws love my big sphinx of quartz.\n"
    )
    # Token calibration (ASCII): 22 lines of ten space-separated 3-digit groups,
    # 000 to 219. The len // 4 estimate and cl100k_base disagree on these, so the
    # chunk split - and the fingerprint - identifies the tokenizer too.
    calibration = "\n" + "## Token Calibration\n" + "\n" + "".join(
        " ".join(f"{i * 10 + j:03d}" for j in range(10)) + "\n"
        for i in range(22)
    )
    return base + calibration


REFERENCE_DOCUMENT: str = _build_reference_document()


def chunk_fingerprint(chunk_bodies: list[str]) -> str:
    """sha256 of the compact JSON list of the chunks' chunk_uids, in order."""
    uids = [chunk_uid(c) for c in chunk_bodies]
    return hashlib.sha256(json.dumps(uids, separators=(",", ":")).encode("utf-8")).hexdigest()


# ══════════════════════════════════════════════════════════════════════════════
# Replica of the fast store's search chunker (its "GM-Chunk Spec")
# ══════════════════════════════════════════════════════════════════════════════

class TokenizerUnavailable(RuntimeError):
    """The configured replica tokenizer cannot be loaded (e.g. tiktoken missing)."""


_TIKTOKEN_ENCODER = None


def token_counter(tokenizer: str) -> Callable[[str], int]:
    """count(s) for the replica: "len4" = max(1, len(s) // 4); "tiktoken" = cl100k_base."""
    if tokenizer == "len4":
        return lambda s: max(1, len(s) // 4)
    if tokenizer == "tiktoken":
        global _TIKTOKEN_ENCODER
        if _TIKTOKEN_ENCODER is None:
            try:
                import tiktoken  # optional; not a GroundCortex dependency
                _TIKTOKEN_ENCODER = tiktoken.get_encoding("cl100k_base")
            except Exception as exc:  # ImportError, or the BPE file cannot be fetched
                raise TokenizerUnavailable(f"tiktoken cl100k_base unavailable: {exc}") from exc
        enc = _TIKTOKEN_ENCODER
        return lambda s: len(enc.encode(s, disallowed_special=()))
    raise TokenizerUnavailable(f"unknown replica tokenizer {tokenizer!r}")


def replica_chunks(
    text: str, tokens: int = 400, overlap: int = 80, count: Callable[[str], int] | None = None,
) -> list[str]:
    """Chunk bodies exactly as the fast store's search chunker produces them.

    Heading lines ("#" at column 0) are hard boundaries; otherwise lines are
    accumulated up to `tokens`; each flush carries trailing lines that fit in
    `overlap` tokens into the next chunk; a single line longer than `tokens` is
    cut into character slices. Bodies are stripped.
    """
    count = count or token_counter("len4")
    if not text.strip():
        return []
    max_t, ov_t = max(8, tokens), max(0, overlap)
    out: list[str] = []
    buf: list[str] = []
    buf_t = 0

    def flush(b: list[str]) -> None:
        body = "".join(b).strip()
        if body:
            out.append(body)

    def carry(b: list[str]) -> tuple[list[str], int]:
        kept: list[str] = []
        c = 0
        for ln in reversed(b):
            n = count(ln)
            if c + n > ov_t:
                break
            kept.insert(0, ln)
            c += n
        return kept, c

    for line in text.splitlines(keepends=True):
        heading, n = line.startswith("#"), count(line)
        if heading and buf_t > 0:
            flush(buf)
            buf, buf_t = carry(buf)
        if not heading and buf_t > 0 and buf_t + n > max_t:
            flush(buf)
            buf, buf_t = carry(buf)
        if n > max_t:
            if buf_t > 0:
                flush(buf)
                buf, buf_t = [], 0
            for off in range(0, len(line), max_t * 4 - ov_t * 4):
                out.append(line[off:off + max_t * 4].strip())
            continue
        buf.append(line)
        buf_t += n
    if buf:
        flush(buf)
    return out


def replica_fingerprint(tokens: int = 400, overlap: int = 80, tokenizer: str = "len4") -> str:
    """chunk_fingerprint of the replica chunker over REFERENCE_DOCUMENT (raw, unaltered)."""
    return chunk_fingerprint(
        replica_chunks(REFERENCE_DOCUMENT, tokens, overlap, token_counter(tokenizer))
    )


# ══════════════════════════════════════════════════════════════════════════════
# Feed client (tolerant: every failure means "usage absent")
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class FeedStatus:
    usable: bool
    reason: str
    url: str = ""
    feed_fingerprint: str | None = None
    replica_fingerprint: str | None = None
    generated_at: str | None = None
    records: int = 0


def _parse_ts(ts: str | None) -> datetime | None:
    if not ts or not isinstance(ts, str):
        return None
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _valid_record(r: object) -> bool:
    return (
        isinstance(r, dict)
        and isinstance(r.get("chunk_uid"), str)
        and isinstance(r.get("retrieval_count"), int) and r["retrieval_count"] >= 0
        and isinstance(r.get("source_revision_count"), int) and r["source_revision_count"] >= 0
        and (r.get("last_accessed_at") is None or isinstance(r.get("last_accessed_at"), str))
    )


def fetch_feed(cc: "ControllerConfig", now: datetime | None = None) -> tuple[dict | None, FeedStatus]:
    """GET <FEED_BASE_URL>/<FEED_WORKSPACE>/signals.json and apply the fingerprint gate.

    Returns (feed, status). feed is None whenever usage must be treated as
    absent: no URL configured, unreachable / timeout, non-200 (401, 404, ...),
    invalid JSON or schema, wrong workspace, stale (older than FEED_MAX_AGE),
    replica tokenizer unavailable, or chunk_fingerprint mismatch.
    """
    import httpx

    now = now or datetime.now(timezone.utc)
    if not cc.feed_base_url:
        return None, FeedStatus(False, "no FEED_BASE_URL configured")
    url = f"{cc.feed_base_url.rstrip('/')}/{quote(cc.feed_workspace)}/{FEED_FILENAME}"
    headers = {"Authorization": f"Bearer {cc.feed_token}"} if cc.feed_token else {}
    try:
        resp = httpx.get(url, headers=headers, timeout=cc.feed_timeout)
    except httpx.HTTPError as exc:
        return None, FeedStatus(False, f"unreachable ({type(exc).__name__})", url)
    if resp.status_code != 200:
        return None, FeedStatus(False, f"HTTP {resp.status_code}", url)
    try:
        feed = resp.json()
    except ValueError:
        return None, FeedStatus(False, "invalid JSON", url)

    if not isinstance(feed, dict) or feed.get("schema_version") != SCHEMA_VERSION:
        return None, FeedStatus(False, "not a signals-v1 feed", url)
    chunks = feed.get("chunks")
    if not isinstance(chunks, list) or not all(_valid_record(r) for r in chunks):
        return None, FeedStatus(False, "invalid chunks array", url)
    status = FeedStatus(
        False, "", url,
        feed_fingerprint=feed.get("chunk_fingerprint"),
        generated_at=feed.get("generated_at"),
        records=len(chunks),
    )
    if feed.get("workspace") != cc.feed_workspace:
        status.reason = f"workspace mismatch ({feed.get('workspace')!r})"
        return None, status
    generated = _parse_ts(feed.get("generated_at"))
    if generated is None:
        status.reason = "missing or invalid generated_at"
        return None, status
    if (now - generated).total_seconds() > cc.feed_max_age:
        status.reason = f"stale (generated {feed.get('generated_at')})"
        return None, status
    try:
        status.replica_fingerprint = replica_fingerprint(
            cc.chunk_tokens, cc.chunk_overlap, cc.chunk_tokenizer
        )
    except TokenizerUnavailable as exc:
        status.reason = f"replica tokenizer unavailable: {exc}"
        return None, status
    if status.replica_fingerprint != status.feed_fingerprint:
        status.reason = "chunk_fingerprint mismatch"
        return None, status
    status.usable = True
    status.reason = "fingerprint match"
    return feed, status


# ══════════════════════════════════════════════════════════════════════════════
# Attribution: experience -> replica chunk(s) -> usage (in memory only)
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class Usage:
    """Window-level usage inherited by one experience from its home chunk."""
    retrieval_count: int
    last_accessed_at: str | None
    source_revision_count: int   # file-level; recorded as context only, never used for routing
    windows: int  # replica chunks containing the experience (the first one is its home chunk)


def _ws(text: str) -> str:
    """Canonicalise, then collapse all whitespace runs to single spaces."""
    return " ".join(canonicalize(text).split())


def _feed_index(feed: dict) -> dict[str, dict]:
    """chunk_uid -> record; duplicates (same text in several files) combined with max."""
    idx: dict[str, dict] = {}
    for r in feed.get("chunks", []):
        uid = r["chunk_uid"]
        if uid not in idx:
            idx[uid] = dict(r)
            continue
        cur = idx[uid]
        cur["retrieval_count"] = max(cur["retrieval_count"], r["retrieval_count"])
        cur["source_revision_count"] = max(cur["source_revision_count"], r["source_revision_count"])
        cur["last_accessed_at"] = _max_ts(cur.get("last_accessed_at"), r.get("last_accessed_at"))
    return idx


def _max_ts(a: str | None, b: str | None) -> str | None:
    if a is None:
        return b
    if b is None:
        return a
    pa, pb = _parse_ts(a), _parse_ts(b)
    if pa is None or pb is None:
        return a if pb is None else b
    return a if pa >= pb else b


def home_chunk_usage(
    windows: list[tuple[str, str]], needle: str, index: dict[str, dict],
) -> Usage | None:
    """Usage of the FIRST replica chunk whose text contains needle.

    Chunks are in document order. The overlap carry only ever repeats text at
    the start of later chunks, so the first containing chunk is where the
    experience appears as new content (its home chunk); later chunks contain it
    only as carry and are ignored. None when no chunk contains it or the home
    chunk is not in the feed.
    """
    holders = [uid for uid, w in windows if needle in w]
    if not holders or holders[0] not in index:
        return None
    r = index[holders[0]]
    return Usage(
        retrieval_count=r["retrieval_count"],
        last_accessed_at=r.get("last_accessed_at"),
        source_revision_count=r["source_revision_count"],
        windows=len(holders),
    )


def attribute_usage(
    experiences: list[Experience],
    source_texts: dict[str, str],
    feed: dict,
    config: "GroundCortexConfig",
    count: Callable[[str], int],
) -> dict[str, Usage | None]:
    """Map each experience to its home fast-store chunk; inherit that chunk's usage.

    For each source, the replica chunker runs over the current source text
    (line endings normalised the way the fast store reads files). An experience
    is contained in a chunk when its BODY - the split chunk without the
    prepended heading chain, recovered by re-running GroundCortex's own
    splitter over the same text - is a substring of the chunk, with both sides
    canonicalised and whitespace-collapsed. The first containing chunk is used
    (home_chunk_usage). No containing chunk, or a home chunk missing from the
    feed => None (usage unknown for that experience).

    Everything computed here is local to this call and discarded on return.
    """
    cc = config.controller
    index = _feed_index(feed)
    out: dict[str, Usage | None] = {e.id: None for e in experiences}
    by_source: dict[str, list[Experience]] = {}
    for e in experiences:
        by_source.setdefault(e.source, []).append(e)

    for source, exps in by_source.items():
        text = source_texts.get(source)
        if text is None:
            continue
        gm_text = text.replace("\r\n", "\n").replace("\r", "\n")
        windows = [
            (chunk_uid(c), _ws(c))
            for c in replica_chunks(gm_text, cc.chunk_tokens, cc.chunk_overlap, count)
        ]
        body_by_raw = {raw: body for raw, body in split_sections_with_body(text, config)}
        for e in exps:
            body = body_by_raw.get(e.raw_content)
            if body is None:
                continue
            needle = _ws(body)
            if not needle:
                continue
            out[e.id] = home_chunk_usage(windows, needle, index)
    return out


def load_source_texts(
    source_ids: list[str], db: "Database", config: "GroundCortexConfig",
) -> dict[str, str]:
    """Current text of each source, kept only if it is the snapshot that was ingested.

    Re-reads local files / re-fetches remote URLs. A source whose current hash
    differs from the stored one (it changed after ingestion) or that cannot be
    read is left out, so its experiences get no usage this run.
    """
    import httpx

    texts: dict[str, str] = {}
    headers = (
        {"Authorization": f"Bearer {config.remote_source_api_key}"}
        if config.remote_source_api_key else {}
    )
    for sid in source_ids:
        try:
            if sid.startswith("file:"):
                text = Path(sid[len("file:"):]).read_text(encoding="utf-8", errors="replace")
            elif sid.startswith(("http://", "https://")):
                resp = httpx.get(sid, headers=headers, timeout=30.0)
                resp.raise_for_status()
                text = resp.text
            else:
                continue
        except Exception as exc:
            logger.info("Controller: cannot read source %s (%s); no usage for it", sid, exc)
            continue
        if hashlib.sha256(text.encode()).hexdigest() != db.get_file_hash(sid):
            logger.info("Controller: source %s changed since ingestion; no usage for it", sid)
            continue
        texts[sid] = text
    return texts


# ══════════════════════════════════════════════════════════════════════════════
# Surprise probe (internal function; forward passes only, never trains)
# ══════════════════════════════════════════════════════════════════════════════

def probe_surprise(
    experiences: list[Experience],
    db: "Database",
    inference_manager,
    run_id: str,
) -> dict[str, float | None]:
    """Surprise per experience = served model's mean token NLL on its validation answer.

    Uses each experience's held-out validation Q&A pair (variant="validation");
    missing pairs are generated with the base model and saved first, exactly as
    the curriculum would. Scoring calls inference_manager.answer_nll() on the
    model currently being served (active adapter, or base). Returns None for an
    experience when no model is loaded, the backend lacks answer_nll, or scoring
    fails - None means "unknown". Persists the values to experience_control.
    """
    result: dict[str, float | None] = {e.id: None for e in experiences}
    if not experiences:
        return result
    ids = [e.id for e in experiences]

    val: dict[str, object] = {}
    for ex in db.get_validation_examples(ids):
        val.setdefault(ex.experience_id, ex)

    scorer = getattr(inference_manager, "answer_nll", None)
    ready = inference_manager is not None and getattr(inference_manager, "is_ready", False)
    if scorer is None or not ready:
        logger.info("Controller: surprise unavailable (no loaded model with answer_nll)")
    else:
        missing = [e for e in experiences if e.id not in val]
        if missing:
            gen = ExampleGenerator(inference_manager.generate_base)
            new_val = [gen.generate_validation(e, run_id) for e in missing]
            db.save_training_examples(new_val)
            for ex in new_val:
                val[ex.experience_id] = ex
        for e in experiences:
            ex = val.get(e.id)
            if ex is None:
                continue
            q = next((m["content"] for m in ex.messages if m["role"] == "user"), "")
            a = next((m["content"] for m in ex.messages if m["role"] == "assistant"), "")
            try:
                s = float(scorer(q, a))
                result[e.id] = s if math.isfinite(s) else None
            except Exception as exc:
                logger.info("Controller: surprise failed for %s: %s", e.id[:8], exc)

    for e in experiences:
        db.upsert_control(e.id, surprise=result[e.id])
    return result


# ══════════════════════════════════════════════════════════════════════════════
# Policy (heuristic scorecard; swappable)
# ══════════════════════════════════════════════════════════════════════════════

_EXACT_PATTERNS = [
    re.compile(r"\d"),                                   # any digit: numbers, dates, versions, IDs
    re.compile(r"\b[A-Z]{2,}[-_]?[A-Z0-9]*\d[A-Z0-9-]*\b"),  # codes like AB-12, X9Z
    re.compile(r"\"[^\"]+\"|“[^”]+”|`[^`]+`"),           # quoted / code strings
    re.compile(r"https?://|\S+@\S+\.\w+"),               # URLs, e-mail addresses
]

_IMPORTANCE_HALF_LIFE_DAYS = 30.0


@dataclass
class Features:
    exact: bool
    usage: Usage | None
    volatile: bool = False
    frequent: bool = False


class HeuristicPolicy:
    """Default routing / priority policy. Replace with a learned policy by
    implementing the same three methods (route, importance, priority)."""

    ROUTES = ("weights", "retrieve", "both", "discard")

    def __init__(self, cc: "ControllerConfig") -> None:
        self.cc = cc

    @staticmethod
    def is_exact(text: str) -> bool:
        return any(p.search(text) for p in _EXACT_PATTERNS)

    def features(self, body: str, usage: Usage | None, slot_edits: int = 0) -> Features:
        """slot_edits: in-place replacements of this fact's slot within the
        volatility window (see slot_edit_times); measured by GroundCortex itself."""
        cc = self.cc
        f = Features(exact=self.is_exact(body), usage=usage)
        f.volatile = cc.volatility_min_edits > 0 and slot_edits >= cc.volatility_min_edits
        if usage is not None:
            f.frequent = usage.retrieval_count >= cc.min_access_count
        return f

    def route(self, f: Features) -> str:
        if f.volatile:
            return "retrieve"         # still being edited: keep it in the fast store
        if f.usage is None:
            # Usage absent: surprise-only mode - every experience stays a weight
            # candidate; exact content is flagged "both" (also keep retrieving it).
            return "both" if f.exact else "weights"
        if f.exact:
            return "both" if f.frequent else "retrieve"
        if f.frequent:
            return "weights"
        if f.usage.retrieval_count == 0:
            return "discard"          # never-accessed one-off
        return "retrieve"

    def importance(self, usage: Usage | None, now: datetime) -> float:
        """log1p(retrieval_count), halved every 30 days since the last access."""
        if usage is None or usage.retrieval_count <= 0:
            return 0.0
        imp = math.log1p(usage.retrieval_count)
        last = _parse_ts(usage.last_accessed_at)
        if last is not None:
            days = max(0.0, (now - last).total_seconds() / 86400.0)
            imp *= 0.5 ** (days / _IMPORTANCE_HALF_LIFE_DAYS)
        return imp

    def priority(self, surprise: float, importance: float, forgetting_risk: float) -> float:
        cc = self.cc
        return (cc.alpha_surprise * surprise
                + cc.beta_importance * importance
                + cc.gamma_forgetting * forgetting_risk)

    # -- spaced repetition (SM-2 style) ----------------------------------------
    def interval_days(self, strength: float) -> float:
        cc = self.cc
        if strength <= 0:
            return cc.sr_initial_interval
        return min(cc.sr_max_interval, cc.sr_initial_interval * cc.sr_ease ** (strength - 1))

    def forgetting_risk(self, state: dict | None, evals: list[dict], now: datetime) -> float:
        """1 - retention, retention = recent probe pass rate * exp(-t / interval).

        t = days since last_consolidated_at; interval = current SR interval.
        Never consolidated => 0 (nothing to forget; novelty is surprise's job).
        """
        last = _parse_ts((state or {}).get("last_consolidated_at"))
        if last is None:
            return 0.0
        t = max(0.0, (now - last).total_seconds() / 86400.0)
        interval = self.interval_days(float((state or {}).get("consolidation_strength") or 0.0))
        recent = evals[-3:]
        pass_rate = (sum(1 for r in recent if r["passed"]) / len(recent)) if recent else 1.0
        return 1.0 - pass_rate * math.exp(-t / interval)


# ══════════════════════════════════════════════════════════════════════════════
# Per-fact churn (volatility), measured from GroundCortex's own snapshots
# ══════════════════════════════════════════════════════════════════════════════

def _slots(rows: list[dict]) -> list[tuple[tuple[str, int], dict]]:
    """Slot key per experience of one snapshot: (heading chain, ordinal under it)."""
    from groundcortex.buffer.db import _legacy_body
    seen: dict[str, int] = {}
    out = []
    for r in rows:
        raw = r["raw_content"]
        chain = raw[: len(raw) - len(_legacy_body(raw))].rstrip("\n")
        n = seen.get(chain, 0)
        seen[chain] = n + 1
        out.append(((chain, n), r))
    return out


def slot_edit_times(history: list[dict]) -> dict[str, list[str]]:
    """In-place replacement times of the slot of each experience in the latest snapshot.

    history: every experience ever ingested from ONE source (any status), in
    insertion order. Consecutive rows sharing created_at form one ingestion
    snapshot. A slot is (heading chain, position among experiences with that
    chain). Between two consecutive snapshots, a slot counts as REPLACED when
    its chunk_uid changed, the old text is gone from the new snapshot and the
    new text was not in the old one - so facts that merely shift position
    (an entry deleted or inserted above them) are not counted as edits.
    Returns {experience_id: [snapshot created_at of each replacement]} for the
    latest snapshot's experiences.
    """
    snaps: list[tuple[str, list[dict]]] = []
    for r in history:
        if not snaps or snaps[-1][0] != r["created_at"]:
            snaps.append((r["created_at"], []))
        snaps[-1][1].append(r)
    if not snaps:
        return {}
    events: dict[tuple[str, int], list[str]] = {}
    prev: dict[tuple[str, int], str] | None = None
    for ts, rows in snaps:
        cur = {k: r["chunk_uid"] for k, r in _slots(rows)}
        if prev is not None:
            prev_uids, cur_uids = set(prev.values()), set(cur.values())
            for k, uid in cur.items():
                old = prev.get(k)
                if old is not None and old != uid and old not in cur_uids and uid not in prev_uids:
                    events.setdefault(k, []).append(ts)
        prev = cur
    return {r["id"]: list(events.get(k, [])) for k, r in _slots(snaps[-1][1])}


# ══════════════════════════════════════════════════════════════════════════════
# Abstraction hook (no-op by default)
# ══════════════════════════════════════════════════════════════════════════════

def abstract(experiences: list[Experience]) -> list[Experience]:
    """FUTURE HOOK - gist / schema extraction. No-op: returns the input unchanged.

    Consolidation keeps today's behaviour (verbatim content + the existing
    5-variant Q&A expansion). A future implementation may merge or rewrite the
    selected experiences here before they are trained.
    """
    return experiences


# ══════════════════════════════════════════════════════════════════════════════
# Scope strategy: the controller as plugged into run_consolidation
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class Decision:
    experience_id: str
    chunk_uid: str | None
    usage: dict | None
    exact: bool
    uid_age: int        # consolidation cycles since this exact text was first ingested
    slot_edits: int     # in-place replacements of the fact's slot within the volatility window
    volatile: bool
    surprise: float | None
    route: str
    mature: bool
    importance: float
    forgetting_risk: float
    priority: float
    rehearsal: bool = False
    selected: bool = False


@dataclass
class ControllerReport:
    feed: dict = field(default_factory=dict)
    decisions: list[Decision] = field(default_factory=list)
    selected_ids: list[str] = field(default_factory=list)


def _iso(dt: datetime) -> str:
    return dt.isoformat()


class ControllerScope(ScopeStrategy):
    """Chooses the run's training scope from routing + priority; updates SR state after."""

    name = "controller"
    # Maturation and volatility advance per consolidation cycle, so the
    # controller runs on every trigger; training is skipped when nothing is
    # pending and the selected content equals the active adapter's.
    runs_without_pending = True

    def __init__(self, config: "GroundCortexConfig", inference_manager=None, policy=None) -> None:
        self.config = config
        self.cc = config.controller
        self.inference_manager = inference_manager
        self.policy = policy or HeuristicPolicy(self.cc)
        self.last_report: ControllerReport | None = None

    # -- selection ---------------------------------------------------------------
    def select(self, db: "Database", run_id: str) -> list[str] | None:
        try:
            return self._select(db, run_id)
        except Exception:
            logger.exception("Controller failed; falling back to the default training scope")
            return None

    def _usage(self, db, candidates, report) -> dict[str, Usage | None]:
        feed, status = fetch_feed(self.cc)
        report.feed = asdict(status)
        logger.info(
            "Controller feed gate: %s (url=%s feed_fp=%s replica_fp=%s records=%d)",
            status.reason, status.url, (status.feed_fingerprint or "-")[:12],
            (status.replica_fingerprint or "-")[:12], status.records,
        )
        if feed is None:
            return {e.id: None for e in candidates}
        count = token_counter(self.cc.chunk_tokenizer)
        texts = load_source_texts(sorted({e.source for e in candidates}), db, self.config)
        return attribute_usage(candidates, texts, feed, self.config, count)

    def _select(self, db: "Database", run_id: str) -> list[str] | None:
        now = datetime.now(timezone.utc)
        candidates = db.get_training_scope()
        report = ControllerReport()
        self.last_report = report
        if not candidates:
            return []

        # prior state (read before this run writes anything), carried across
        # re-ingestion by chunk_uid
        ids = [e.id for e in candidates]
        uids = sorted({e.chunk_uid for e in candidates if e.chunk_uid})
        own = db.get_control(ids)
        inherited = db.latest_control_by_chunk_uid(uids)

        # (a)+(b) usage via feed + in-memory attribution (discarded after this call)
        usage = self._usage(db, candidates, report)

        # surprise (internal probe on the served model)
        surprise = probe_surprise(candidates, db, self.inference_manager, run_id)

        evals = db.evals_by_chunk_uid(uids)
        first_seen = db.first_seen_by_chunk_uid(uids)
        bodies = self._bodies(candidates)

        # per-fact churn: uid age (cycles) and slot edits within the window
        edit_times: dict[str, list[str]] = {}
        for source in sorted({e.source for e in candidates}):
            edit_times.update(slot_edit_times(db.get_source_history(source)))
        window_start = db.nth_latest_cycle_start(self.cc.volatility_window)

        known = [s for s in surprise.values() if s is not None]
        surprise_fill = sum(known) / len(known) if known else 0.0

        decisions: dict[str, Decision] = {}
        for e in candidates:
            state = own.get(e.id) or inherited.get(e.chunk_uid or "")
            carry = {}
            if e.id not in own and state:
                carry = {k: state.get(k) for k in
                         ("consolidation_strength", "last_consolidated_at", "next_review_at")}
            u = usage.get(e.id)
            uid_age = db.count_cycles_since(first_seen.get(e.chunk_uid or "", e.created_at))
            edits = sum(1 for ts in edit_times.get(e.id, []) if ts > window_start)
            f = self.policy.features(bodies.get(e.id, e.raw_content), u, edits)
            route = self.policy.route(f)                                    # (c)
            mature = True
            if route in ("weights", "both") and self.cc.maturation_cycles > 0:   # (d)
                mature = uid_age >= self.cc.maturation_cycles
            importance = self.policy.importance(u, now)
            risk = self.policy.forgetting_risk(state, evals.get(e.chunk_uid or "", []), now)
            s = surprise.get(e.id)
            prio = self.policy.priority(s if s is not None else surprise_fill, importance, risk)
            decisions[e.id] = Decision(
                experience_id=e.id, chunk_uid=e.chunk_uid,
                usage=asdict(u) if u is not None else None, exact=f.exact,
                uid_age=uid_age, slot_edits=edits, volatile=f.volatile,
                surprise=s, route=route, mature=mature, importance=importance,
                forgetting_risk=risk, priority=prio,
            )
            fields = {"route": route, **carry}
            if u is not None:
                fields["importance"] = importance
            db.upsert_control(e.id, **fields)

        # (e) prioritisation: top-k + spaced-repetition rehearsal set
        weight_cands = [d for d in decisions.values()
                        if d.route in ("weights", "both") and d.mature]
        rehearsal = []
        for d in weight_cands:
            st = own.get(d.experience_id) or inherited.get(d.chunk_uid or "") or {}
            due = _parse_ts(st.get("next_review_at"))
            if st.get("last_consolidated_at") and due is not None and due <= now:
                d.rehearsal = True
                rehearsal.append(d)
        ranked = sorted((d for d in weight_cands if not d.rehearsal),
                        key=lambda d: (-d.priority, d.experience_id))
        top = ranked[: max(0, self.cc.budget_k)]
        chosen = {d.experience_id for d in rehearsal + top}

        by_id = {e.id: e for e in candidates}
        selected_exps = abstract([by_id[i] for i in
                                  sorted(chosen, key=lambda i: -decisions[i].priority)])
        selected = [e.id for e in selected_exps]
        for i in selected:
            if i in decisions:
                decisions[i].selected = True

        report.decisions = sorted(decisions.values(), key=lambda d: -d.priority)
        report.selected_ids = selected
        for d in report.decisions:
            logger.info("Controller decision %s", json.dumps(asdict(d), default=str))
        logger.info(
            "Controller selected %d/%d experiences (%d rehearsal, budget %d; usage %s)",
            len(selected), len(candidates), len(rehearsal), self.cc.budget_k,
            "present" if report.feed.get("usable") else "absent",
        )
        return selected

    def scope_unchanged(self, db: "Database", scope_ids: list[str]) -> bool:
        """True when the selection holds exactly the texts (chunk_uids) of the active adapter."""
        active = db.get_active_run()
        if active is None:
            return False
        trained = {e.chunk_uid for e in db.get_experiences(active.experience_ids)}
        chosen = {e.chunk_uid for e in db.get_experiences(scope_ids)}
        return (len(active.experience_ids) == len(trained)
                and len(scope_ids) == len(chosen) and trained == chosen)

    def _bodies(self, candidates: list[Experience]) -> dict[str, str]:
        """Experience body (without heading chain) for the exactness heuristic."""
        from groundcortex.buffer.db import _legacy_body
        return {e.id: _legacy_body(e.raw_content) for e in candidates}

    # -- after the run ---------------------------------------------------------------
    def after_run(self, db: "Database", *, run_id: str, scope_ids: list[str] | None,
                  passed: bool) -> None:
        """SM-2 style update for every trained experience once its adapter is active.

        Success (no failed probe this run): strength += 1. Lapse (a probe failed):
        strength = 0. Then last_consolidated_at = now and next_review_at = now +
        interval(strength). A no-pass adapter is not served, so nothing changes.
        """
        if not passed or not scope_ids:
            return
        now = datetime.now(timezone.utc)
        own = db.get_control(scope_ids)
        failed = {r["experience_id"] for r in db.get_experience_evals(run_id=run_id)
                  if not r["passed"]}
        for eid in scope_ids:
            strength = float((own.get(eid) or {}).get("consolidation_strength") or 0.0)
            strength = 0.0 if eid in failed else strength + 1.0
            interval = self.policy.interval_days(strength)
            db.upsert_control(
                eid,
                consolidation_strength=strength,
                last_consolidated_at=_iso(now),
                next_review_at=_iso(now + timedelta(days=interval)),
            )
