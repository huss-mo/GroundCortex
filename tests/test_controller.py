"""Tests for the consolidation controller (groundcortex/controller.py)."""
from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import unicodedata
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import httpx
import pytest

from groundcortex.buffer.db import Database
from groundcortex.config import ControllerConfig, GroundCortexConfig
from groundcortex.ingestion.file_adapter import FileAdapter
from groundcortex.pipeline.models import Experience, TrainingExample

LEN4_FP = "7a142656ad3da7a25fa424b7202dc2c82edb4f760e2cd11687835e14ce8a252c"
TIKTOKEN_FP = "3fae38d07dc09d860a92e70803e9f3ca3407670ff928270269f2665587a78f36"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run(coro):
    return asyncio.run(coro)


def _now_z(delta_s: float = 0) -> str:
    dt = datetime.now(timezone.utc) + timedelta(seconds=delta_s)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _cfg(tmp_path, controller: dict | None = None, **kwargs) -> GroundCortexConfig:
    kwargs.setdefault("root_dir", tmp_path)
    kwargs.setdefault("eval_enabled", False)
    kwargs.setdefault("model_name", "test-model")
    kwargs.setdefault("source_paths", [])
    kwargs.setdefault("remote_source_urls", [])
    kwargs.setdefault("offload_during_training", False)
    cc = {"enabled": True, "feed_base_url": "http://feed.test", "maturation_cycles": 0}
    cc.update(controller or {})
    return GroundCortexConfig(_env_file=None, controller=ControllerConfig(**cc), **kwargs)


class FakeManager:
    """Inference manager stand-in: base generation fails (template fallback),
    answer_nll returns a deterministic value per answer."""

    is_ready = True

    def __init__(self, nll: dict[str, float] | None = None, fail: bool = False):
        self.nll = nll or {}
        self.fail = fail
        self.scored: list[tuple[str, str]] = []
        self.loaded: list[str] = []

    def generate_base(self, messages, max_new_tokens=512):
        raise RuntimeError("no generation in tests")

    def answer_nll(self, question, answer):
        if self.fail:
            raise RuntimeError("boom")
        self.scored.append((question, answer))
        for key, val in self.nll.items():
            if key in answer:
                return val
        return 1.0

    def list_loaded_adapters(self):
        return list(self.loaded)

    def load_adapter(self, path, version):
        self.loaded.append(version)

    def set_active(self, version):
        pass


MEMORY_MD = (
    "# Long-Term Memory\n"
    "\n"
    "## 2026-11-01 10:00\n"
    "\n"
    "The research cluster is named Driftwood and it runs in the basement lab.\n"
    "\n"
    "## 2026-11-01 10:05\n"
    "\n"
    "Mara prefers green tea over coffee during the morning planning meeting.\n"
    "\n"
    "## 2026-11-01 10:10\n"
    "\n"
    "The badge code for the north door is QX-4471.\n"
)


def _write_source(tmp_path, text=MEMORY_MD, name="MEMORY.md"):
    p = tmp_path / name
    p.write_bytes(text.encode("utf-8"))  # exact bytes, no newline translation
    return p


def _feed_for(text: str, counts: dict[int, int] | None = None, revisions: int = 0,
              cc: ControllerConfig | None = None, **over) -> dict:
    """A signals-v1 feed built the way the fast store would, from text."""
    from groundcortex.controller import chunk_uid, replica_chunks, replica_fingerprint, token_counter
    cc = cc or ControllerConfig()
    norm = text.replace("\r\n", "\n").replace("\r", "\n")
    chunks = replica_chunks(norm, cc.chunk_tokens, cc.chunk_overlap, token_counter("len4"))
    counts = counts or {}
    feed = {
        "schema_version": "signals-v1",
        "chunk_fingerprint": replica_fingerprint(),
        "generated_at": _now_z(),
        "workspace": cc.feed_workspace,
        "chunks": [
            {
                "chunk_uid": chunk_uid(c),
                "source": f"{cc.feed_workspace}/MEMORY.md",
                "created_at": _now_z(-3600),
                "retrieval_count": counts.get(i, 0),
                "last_accessed_at": _now_z(-60) if counts.get(i, 0) else None,
                "source_revision_count": revisions,
            }
            for i, c in enumerate(chunks)
        ],
    }
    feed.update(over)
    return feed


def _serve(feed=None, status=200, exc=None):
    """Patch httpx.get to serve a feed (or fail)."""
    def fake_get(url, headers=None, timeout=None):
        if exc is not None:
            raise exc
        req = httpx.Request("GET", url)
        if isinstance(feed, (dict, list)):
            return httpx.Response(status, json=feed, request=req)
        return httpx.Response(status, text=feed or "", request=req)
    return patch.object(httpx, "get", side_effect=fake_get)


def _ingest(tmp_path, db, text=MEMORY_MD, **cfg_kw):
    path = _write_source(tmp_path, text)
    cfg = _cfg(tmp_path, source_paths=[path], **cfg_kw)
    FileAdapter(cfg, db).ingest()
    return cfg, path


def _exp_by_text(db, needle) -> Experience:
    return next(e for e in db.get_training_scope() if needle in e.raw_content)


# ---------------------------------------------------------------------------
# Shared constants (1)-(4)
# ---------------------------------------------------------------------------

class TestSharedConstants:
    def test_canonicalize_line_endings(self):
        from groundcortex.controller import canonicalize
        assert canonicalize("a\r\nb") == "a\nb"
        assert canonicalize("a\rb") == "a\nb"
        assert canonicalize("a\r\r\nb") == "a\n\nb"

    def test_canonicalize_nfc(self):
        from groundcortex.controller import canonicalize
        nfd = "Cafe" + chr(0x0301)
        assert canonicalize(nfd) == "Caf" + chr(0x00E9)
        assert unicodedata.is_normalized("NFC", canonicalize(nfd))

    def test_canonicalize_does_nothing_else(self):
        from groundcortex.controller import canonicalize
        s = "  Mixed Case\t\twith   spaces  \n"
        assert canonicalize(s) == s

    def test_chunk_uid_stable_across_crlf_and_lf(self):
        from groundcortex.controller import chunk_uid
        assert chunk_uid("line one\r\nline two") == chunk_uid("line one\nline two")
        assert chunk_uid("line one\rline two") == chunk_uid("line one\nline two")

    def test_chunk_uid_stable_across_nfc_and_nfd(self):
        from groundcortex.controller import chunk_uid
        nfc = "Caf" + chr(0x00E9) + " Section"
        nfd = "Cafe" + chr(0x0301) + " Section"
        assert nfc != nfd
        assert chunk_uid(nfc) == chunk_uid(nfd)

    def test_chunk_uid_is_sha256_of_canonical_utf8(self):
        from groundcortex.controller import chunk_uid
        assert chunk_uid("abc") == hashlib.sha256(b"abc").hexdigest()

    def test_reference_document_check_values(self):
        from groundcortex.controller import REFERENCE_DOCUMENT
        assert len(REFERENCE_DOCUMENT) == 1275
        assert len(REFERENCE_DOCUMENT.encode("utf-8")) == 1277
        assert hashlib.sha256(REFERENCE_DOCUMENT.encode("utf-8")).hexdigest() == (
            "241daa808db445f08974976f3653a5583ac62f48102797306cf1aa8e45b0005e"
        )
        assert "\r\n" in REFERENCE_DOCUMENT
        assert chr(0x00E9) in REFERENCE_DOCUMENT and "e" + chr(0x0301) in REFERENCE_DOCUMENT

    def test_reference_document_base_part(self):
        from groundcortex.controller import REFERENCE_DOCUMENT
        base = REFERENCE_DOCUMENT.split("\n## Token Calibration")[0]
        assert len(base) == 372
        assert hashlib.sha256(base.encode("utf-8")).hexdigest() == (
            "da6480317b612778599ac8b03b0e5cdcc587031e14407419b0d26b46edbe2f61"
        )
        assert "000 001 002 003 004 005 006 007 008 009\n" in REFERENCE_DOCUMENT
        assert REFERENCE_DOCUMENT.endswith("210 211 212 213 214 215 216 217 218 219\n")


# ---------------------------------------------------------------------------
# Replica chunker + fingerprint
# ---------------------------------------------------------------------------

class TestReplicaChunker:
    def test_len4_fingerprint_matches_fast_store_default(self):
        from groundcortex.controller import replica_fingerprint
        assert replica_fingerprint(400, 80, "len4") == LEN4_FP

    def test_fingerprint_deterministic(self):
        from groundcortex.controller import replica_fingerprint
        assert replica_fingerprint() == replica_fingerprint() == LEN4_FP

    def test_len4_reference_chunks(self):
        from groundcortex.controller import REFERENCE_DOCUMENT, chunk_uid, replica_chunks
        chunks = replica_chunks(REFERENCE_DOCUMENT)
        assert len(chunks) == 5
        assert [chunk_uid(c) for c in chunks[:4]] == [
            "af620b38936c04d7c860afd3ed564ac38348442996b26e433900da3383892b7f",
            "8cc1e32434d2363279dc5c3a7fd9e8e70b0b6bcacd4042b3edbe1da1413c8d69",
            "4758674bc3b0d3bab56a72e58309d1e4fb7cc841fb781b49d8c91af0a13b2e19",
            "d8673c8cb13b69b533ac9824bb7538d3d0662d7d0abb7ecc0b5937953b716fd5",
        ]
        assert chunk_uid(chunks[4]) == (
            "4bb139e766616492b7f9fd626b9979a096568f3c7c20f78c69574a30233699ee"
        )
        assert "\r\n" in chunks[1] and "\r\n" not in chunks[0]

    def test_tiktoken_fingerprint_matches(self):
        pytest.importorskip("tiktoken")
        from groundcortex.controller import TokenizerUnavailable, replica_fingerprint
        try:
            fp = replica_fingerprint(400, 80, "tiktoken")
        except TokenizerUnavailable as exc:  # BPE file not downloadable offline
            pytest.skip(str(exc))
        assert fp == TIKTOKEN_FP

    def test_other_parameters_change_fingerprint(self):
        from groundcortex.controller import replica_fingerprint
        assert replica_fingerprint(200, 80, "len4") != LEN4_FP
        assert replica_fingerprint(400, 0, "len4") != LEN4_FP

    def test_tiktoken_unavailable_raises(self, monkeypatch):
        import builtins
        import groundcortex.controller as ctl
        monkeypatch.setattr(ctl, "_TIKTOKEN_ENCODER", None)
        real_import = builtins.__import__

        def no_tiktoken(name, *a, **k):
            if name == "tiktoken":
                raise ImportError("no tiktoken")
            return real_import(name, *a, **k)

        monkeypatch.setattr(builtins, "__import__", no_tiktoken)
        with pytest.raises(ctl.TokenizerUnavailable):
            ctl.token_counter("tiktoken")

    def test_empty_text(self):
        from groundcortex.controller import replica_chunks
        assert replica_chunks("   \n\n") == []

    def test_heading_is_hard_boundary_with_overlap_carry(self):
        from groundcortex.controller import replica_chunks
        chunks = replica_chunks("intro line\n# H\nbody\n")
        assert chunks == ["intro line", "intro line\n# H\nbody"]

    def test_long_line_is_sliced(self):
        from groundcortex.controller import replica_chunks
        line = "x" * 100 + "\n"
        chunks = replica_chunks("short\n" + line, tokens=8, overlap=2)
        # Soft flush with carry, then the long-line flush re-emits the carried
        # buffer (the fast store's algorithm does the same); then 32-char slices
        # (8 tokens * 4) at a step of 32 - 2*4 = 24.
        assert chunks[:2] == ["short", "short"]
        assert chunks[2] == "x" * 32
        assert chunks[-1] == "xxxx"
        assert len(chunks) == 2 + len(range(0, 101, 24))


# ---------------------------------------------------------------------------
# Feed client + fingerprint gate
# ---------------------------------------------------------------------------

class TestFeedGate:
    def _cc(self, **kw):
        base = {"feed_base_url": "http://feed.test/", "feed_workspace": "ws1"}
        base.update(kw)
        return ControllerConfig(**base)

    def test_match_is_usable(self):
        from groundcortex.controller import fetch_feed
        cc = self._cc()
        feed = _feed_for(MEMORY_MD, cc=cc)
        with _serve(feed) as g:
            got, status = fetch_feed(cc)
        assert status.usable and got is not None
        assert status.reason == "fingerprint match"
        assert g.call_args.args[0] == "http://feed.test/ws1/signals.json"

    def test_token_sent_as_bearer(self):
        from groundcortex.controller import fetch_feed
        cc = self._cc(feed_token="s3cret")
        with _serve(_feed_for(MEMORY_MD, cc=cc)) as g:
            fetch_feed(cc)
        assert g.call_args.kwargs["headers"] == {"Authorization": "Bearer s3cret"}

    def test_fingerprint_mismatch_is_absent(self):
        from groundcortex.controller import fetch_feed
        cc = self._cc()
        with _serve(_feed_for(MEMORY_MD, cc=cc, chunk_fingerprint="0" * 64)):
            got, status = fetch_feed(cc)
        assert got is None and status.reason == "chunk_fingerprint mismatch"

    def test_tiktoken_replica_against_len4_feed_is_absent(self, monkeypatch):
        import groundcortex.controller as ctl

        def unavailable(name):
            raise ctl.TokenizerUnavailable("tiktoken cl100k_base unavailable")

        cc = self._cc(chunk_tokenizer="tiktoken")
        with _serve(_feed_for(MEMORY_MD, cc=cc)):
            monkeypatch.setattr(ctl, "token_counter", unavailable)
            got, status = ctl.fetch_feed(cc)
        assert got is None and "tokenizer unavailable" in status.reason

    @pytest.mark.parametrize("code", [401, 403, 404, 500])
    def test_http_error_is_absent(self, code):
        from groundcortex.controller import fetch_feed
        with _serve("nope", status=code):
            got, status = fetch_feed(self._cc())
        assert got is None and status.reason == f"HTTP {code}"

    def test_unreachable_is_absent(self):
        from groundcortex.controller import fetch_feed
        with _serve(exc=httpx.ConnectError("refused")):
            got, status = fetch_feed(self._cc())
        assert got is None and status.reason.startswith("unreachable")

    def test_timeout_is_absent(self):
        from groundcortex.controller import fetch_feed
        with _serve(exc=httpx.ReadTimeout("slow")):
            got, status = fetch_feed(self._cc())
        assert got is None and "ReadTimeout" in status.reason

    def test_stale_is_absent(self):
        from groundcortex.controller import fetch_feed
        cc = self._cc(feed_max_age=60)
        with _serve(_feed_for(MEMORY_MD, cc=cc, generated_at=_now_z(-3600))):
            got, status = fetch_feed(cc)
        assert got is None and status.reason.startswith("stale")

    def test_wrong_workspace_is_absent(self):
        from groundcortex.controller import fetch_feed
        cc = self._cc()
        with _serve(_feed_for(MEMORY_MD, cc=cc, workspace="other")):
            got, status = fetch_feed(cc)
        assert got is None and "workspace" in status.reason

    @pytest.mark.parametrize("bad", [
        "not json",
        {"schema_version": "signals-v0", "chunks": []},
        {"schema_version": "signals-v1", "chunks": [{"chunk_uid": 1}]},
    ])
    def test_invalid_payload_is_absent(self, bad):
        from groundcortex.controller import fetch_feed
        with _serve(bad):
            got, status = fetch_feed(self._cc())
        assert got is None

    def test_no_url_is_absent_without_request(self):
        from groundcortex.controller import fetch_feed
        with _serve({}) as g:
            got, status = fetch_feed(ControllerConfig())
        assert got is None and not g.called


# ---------------------------------------------------------------------------
# Attribution (experience -> replica chunks -> usage)
# ---------------------------------------------------------------------------

class TestAttribution:
    def test_matches_body_without_heading_chain(self, tmp_path, db):
        from groundcortex.controller import (
            attribute_usage, load_source_texts, replica_chunks, token_counter,
        )
        cfg, _ = _ingest(tmp_path, db)
        exps = db.get_training_scope()
        assert len(exps) == 3
        # The stored raw_content carries the heading chain, so a naive substring
        # test against the fast store's chunks fails.
        chunks = replica_chunks(MEMORY_MD)
        assert not any(e.raw_content in c for e in exps for c in chunks)

        feed = _feed_for(MEMORY_MD, counts={i: 1 for i in range(len(chunks))})
        texts = load_source_texts([exps[0].source], db, cfg)
        usage = attribute_usage(exps, texts, feed, cfg, token_counter("len4"))
        assert all(usage[e.id] is not None for e in exps)

    def test_home_chunk_is_first_containing_chunk(self, tmp_path, db):
        from groundcortex.controller import (
            _ws, attribute_usage, load_source_texts, replica_chunks, token_counter,
        )
        cfg, _ = _ingest(tmp_path, db)
        chunks = replica_chunks(MEMORY_MD)
        driftwood = _exp_by_text(db, "Driftwood")
        needle = "The research cluster is named Driftwood"
        holders = [i for i, c in enumerate(chunks) if needle in c]
        # own chunk + the following chunks that carry it as overlap (80 tokens
        # of carry hold several short entries)
        assert len(holders) >= 2
        counts = {holders[0]: 2, holders[-1]: 7}
        feed = _feed_for(MEMORY_MD, counts=counts, revisions=3)
        texts = load_source_texts([driftwood.source], db, cfg)
        usage = attribute_usage([driftwood], texts, feed, cfg, token_counter("len4"))[driftwood.id]
        assert usage.retrieval_count == 2          # home chunk only; carry hits ignored
        assert usage.windows == len(holders)
        assert usage.source_revision_count == 3    # context only
        assert usage.last_accessed_at is not None
        assert _ws(" a\n  b ") == "a b"

    def test_carry_hits_do_not_leak_to_earlier_fact(self, tmp_path, db):
        from groundcortex.controller import attribute_usage, load_source_texts, replica_chunks, token_counter
        cfg, _ = _ingest(tmp_path, db)
        chunks = replica_chunks(MEMORY_MD)
        last = len(chunks) - 1                     # home of the badge-code fact, carries all others
        feed = _feed_for(MEMORY_MD, counts={last: 9})
        exps = db.get_training_scope()
        texts = load_source_texts([exps[0].source], db, cfg)
        usage = attribute_usage(exps, texts, feed, cfg, token_counter("len4"))
        got = {e.raw_content.split("\n")[-1][:12]: usage[e.id].retrieval_count for e in exps}
        assert got == {"The research": 0, "Mara prefers": 0, "The badge co": 9}

    def test_home_chunk_missing_from_feed_is_unknown(self, tmp_path, db):
        from groundcortex.controller import attribute_usage, load_source_texts, chunk_uid, replica_chunks, token_counter
        cfg, _ = _ingest(tmp_path, db)
        feed = _feed_for(MEMORY_MD, counts={3: 5})
        home = replica_chunks(MEMORY_MD)[1]        # Driftwood's home chunk
        feed["chunks"] = [r for r in feed["chunks"] if r["chunk_uid"] != chunk_uid(home)]
        drift = _exp_by_text(db, "Driftwood")
        texts = load_source_texts([drift.source], db, cfg)
        assert attribute_usage([drift], texts, feed, cfg, token_counter("len4"))[drift.id] is None

    def test_word_split_windows_match_across_line_breaks(self, tmp_path, db):
        from groundcortex.controller import attribute_usage, load_source_texts, token_counter
        words = [f"word{i}" for i in range(70)]
        para = "\n".join(" ".join(words[i:i + 7]) for i in range(0, 70, 7))  # hard-wrapped
        text = "## 2026-11-01 11:00\n\n" + para + "\n"
        cfg, _ = _ingest(tmp_path, db, text=text)
        exps = db.get_training_scope()
        assert len(exps) == 2   # 70 words -> two 50-word windows (5 overlap)
        feed = _feed_for(text, counts={0: 4})
        texts = load_source_texts([exps[0].source], db, cfg)
        usage = attribute_usage(exps, texts, feed, cfg, token_counter("len4"))
        assert [usage[e.id].retrieval_count for e in exps] == [4, 4]

    def test_crlf_and_nfd_source_still_matches(self, tmp_path, db):
        from groundcortex.controller import attribute_usage, load_source_texts, token_counter
        text = ("## 2026-11-01 12:00\r\n\r\nThe cafe" + chr(0x0301)
                + " on the corner opens at seven every weekday.\r\n")
        cfg, _ = _ingest(tmp_path, db, text=text)
        exps = db.get_training_scope()
        # The fast store reads with universal newlines; its feed hashes canonical text.
        feed = _feed_for(text, counts={0: 3})
        texts = load_source_texts([exps[0].source], db, cfg)
        usage = attribute_usage(exps, texts, feed, cfg, token_counter("len4"))
        assert usage[exps[0].id].retrieval_count == 3

    def test_unmatched_or_changed_source_is_unknown(self, tmp_path, db):
        from groundcortex.controller import attribute_usage, load_source_texts, token_counter
        cfg, path = _ingest(tmp_path, db)
        exps = db.get_training_scope()
        # feed built from different text: no chunk_uid overlaps
        feed = _feed_for("## other\n\nUnrelated text entirely here.\n", counts={0: 9})
        texts = load_source_texts([exps[0].source], db, cfg)
        usage = attribute_usage(exps, texts, feed, cfg, token_counter("len4"))
        assert all(v is None for v in usage.values())
        # source edited after ingestion -> not used for attribution at all
        path.write_text(MEMORY_MD + "\n## new\n\nAnother fact appended later on.\n", encoding="utf-8")
        assert load_source_texts([exps[0].source], db, cfg) == {}


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------

class TestPolicy:
    def _p(self, **kw):
        from groundcortex.controller import HeuristicPolicy
        return HeuristicPolicy(ControllerConfig(**kw))

    def _u(self, count=0, rev=0, last=None):
        from groundcortex.controller import Usage
        return Usage(count, last, rev, 1)

    @pytest.mark.parametrize("text,exact", [
        ("The badge code is QX-4471.", True),
        ('He said "always on Fridays".', True),
        ("Docs at https://example.org/x", True),
        ("Mara prefers green tea over coffee.", False),
    ])
    def test_exactness(self, text, exact):
        assert self._p().is_exact(text) is exact

    def test_routes(self):
        p = self._p(volatility_min_edits=2, min_access_count=2)
        r = lambda body, u, edits=0: p.route(p.features(body, u, edits))  # noqa: E731
        plain, exact = "Mara prefers green tea.", "Door code QX-4471."
        assert r(plain, None) == "weights"            # usage absent: surprise-only
        assert r(exact, None) == "both"
        assert r(plain, self._u(9), edits=2) == "retrieve"   # volatile (edited twice)
        assert r(plain, None, edits=2) == "retrieve"         # volatility is local: no feed needed
        assert r(plain, self._u(9), edits=1) == "weights"    # one edit: not volatile
        assert r(plain, self._u(9, rev=500)) == "weights"    # file-level revisions ignored
        assert r(exact, self._u(9)) == "both"              # exact + frequent
        assert r(exact, self._u(0)) == "retrieve"          # exact, rarely used
        assert r(plain, self._u(3)) == "weights"           # stable + frequent
        assert r(plain, self._u(0)) == "discard"           # never-accessed one-off
        assert r(plain, self._u(1)) == "retrieve"          # else

    def test_volatility_disabled_with_zero_min_edits(self):
        p = self._p(volatility_min_edits=0)
        assert p.features("text", None, slot_edits=9).volatile is False

    def test_priority_formula(self):
        p = self._p(alpha_surprise=2.0, beta_importance=3.0, gamma_forgetting=5.0)
        assert p.priority(1.0, 1.0, 1.0) == 10.0

    def test_importance(self):
        import math
        p = self._p()
        now = datetime.now(timezone.utc)
        assert p.importance(None, now) == 0.0
        assert p.importance(self._u(3, last=_now_z()), now) == pytest.approx(math.log1p(3), rel=1e-3)
        old = (now - timedelta(days=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
        assert p.importance(self._u(3, last=old), now) == pytest.approx(math.log1p(3) / 2, rel=1e-3)

    def test_sr_intervals(self):
        p = self._p(sr_initial_interval=1, sr_ease=2.5, sr_max_interval=30)
        assert [p.interval_days(s) for s in (0, 1, 2, 3, 9)] == [1, 1, 2.5, 6.25, 30]

    def test_forgetting_risk(self):
        p = self._p()
        now = datetime.now(timezone.utc)
        assert p.forgetting_risk(None, [], now) == 0.0
        fresh = {"last_consolidated_at": now.isoformat(), "consolidation_strength": 1}
        assert p.forgetting_risk(fresh, [], now) == pytest.approx(0.0, abs=1e-6)
        assert p.forgetting_risk(fresh, [{"passed": 0}], now) == pytest.approx(1.0)
        later = now + timedelta(days=1)
        assert 0.6 < p.forgetting_risk(fresh, [], later) < 0.7   # 1 - e^-1

    def test_abstract_hook_is_noop(self):
        from groundcortex.controller import abstract
        exps = [Experience(source="s", raw_content="x", content_hash="h")]
        assert abstract(exps) is exps


# ---------------------------------------------------------------------------
# Surprise probe
# ---------------------------------------------------------------------------

class TestSurpriseProbe:
    def test_persists_surprise_and_never_trains(self, tmp_path, db):
        from groundcortex.controller import probe_surprise
        _ingest(tmp_path, db)
        exps = db.get_training_scope()
        mgr = FakeManager(nll={"Driftwood": 4.5, "green tea": 0.5})
        with patch("groundcortex.sweep.create_trainer") as ct, \
             patch("groundcortex.training.trainer.create_trainer") as ct2:
            out = probe_surprise(exps, db, mgr, "run-x")
        ct.assert_not_called()
        ct2.assert_not_called()
        assert db.list_runs() == []
        assert db.get_active_sweep() is None
        ctrl = db.get_control([e.id for e in exps])
        by_text = {e.raw_content: out[e.id] for e in exps}
        assert next(v for k, v in by_text.items() if "Driftwood" in k) == 4.5
        assert next(v for k, v in by_text.items() if "green tea" in k) == 0.5
        assert all(ctrl[e.id]["surprise"] == out[e.id] for e in exps)
        # validation probes were created (and are reused by the curriculum later)
        assert len(db.get_validation_examples([e.id for e in exps])) == 3
        assert len(mgr.scored) == 3

    def test_reuses_existing_validation_example(self, db):
        from groundcortex.controller import probe_surprise
        exp = Experience(source="s", raw_content="A fact worth checking.", content_hash="h")
        db.add_experience(exp)
        db.save_training_examples([TrainingExample(
            run_id="r0", experience_id=exp.id, variant="validation",
            messages=[{"role": "user", "content": "Q?"}, {"role": "assistant", "content": "ANS"}],
        )])
        mgr = FakeManager()
        probe_surprise([exp], db, mgr, "r1")
        assert mgr.scored == [("Q?", "ANS")]
        assert len(db.get_validation_examples([exp.id])) == 1

    def test_backend_without_scorer_gives_unknown(self, db):
        from groundcortex.controller import probe_surprise
        exp = Experience(source="s", raw_content="A fact worth checking.", content_hash="h")
        db.add_experience(exp)
        mgr = MagicMock(spec=["generate_base", "is_ready"])
        mgr.is_ready = True
        assert probe_surprise([exp], db, mgr, "r") == {exp.id: None}
        assert probe_surprise([exp], db, None, "r") == {exp.id: None}
        assert db.get_control([exp.id])[exp.id]["surprise"] is None

    def test_scoring_failure_gives_unknown(self, db):
        from groundcortex.controller import probe_surprise
        exp = Experience(source="s", raw_content="A fact worth checking.", content_hash="h")
        db.add_experience(exp)
        assert probe_surprise([exp], db, FakeManager(fail=True), "r") == {exp.id: None}


class _Tok:
    """Character-level fake tokenizer with a trivial chat template."""

    eos_token_id = None

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kw):
        return "<u>" + messages[-1]["content"] + "<a>"

    def __call__(self, text, add_special_tokens=False, return_tensors=None):
        return {"input_ids": [ord(c) % 50 for c in text]}

    def encode(self, text, add_special_tokens=False):
        return [ord(c) % 50 for c in text]


class TestAnswerNll:
    def test_peft_scores_answer_tokens_only(self, tmp_path):
        import types

        import torch
        from groundcortex.inference.manager import InferenceManager

        class FakeModel:
            def __call__(self, input_ids, labels):
                self.ids, self.labels = input_ids, labels
                return types.SimpleNamespace(loss=torch.tensor(2.5))

        m = InferenceManager(_cfg(tmp_path))
        m._device = "cpu"
        m._base_model, m._tokenizer = FakeModel(), _Tok()
        assert m.answer_nll("Q?", "ans") == 2.5
        n_prompt = len("<u>Q?<a>")
        labels = m._base_model.labels[0].tolist()
        assert labels[:n_prompt] == [-100] * n_prompt
        assert labels[n_prompt:] == m._base_model.ids[0].tolist()[n_prompt:]
        assert len(labels) == n_prompt + 3

    def test_peft_requires_loaded_model(self, tmp_path):
        from groundcortex.inference.manager import InferenceManager
        with pytest.raises(RuntimeError):
            InferenceManager(_cfg(tmp_path)).answer_nll("q", "a")

    def test_mlx_uniform_logits_give_log_vocab(self, tmp_path):
        mx = pytest.importorskip("mlx.core")
        import math

        import mlx.nn as nn
        from groundcortex.inference.mlx_manager import MLXInferenceManager

        class Uniform(nn.Module):
            def __call__(self, ids):
                return mx.zeros((ids.shape[0], ids.shape[1], 50))

        m = MLXInferenceManager(_cfg(tmp_path))
        m._model, m._tokenizer = Uniform(), _Tok()
        m._model.train()
        assert m.answer_nll("Q?", "answer") == pytest.approx(math.log(50), rel=1e-5)
        assert m._model.training is True      # training flag restored


# ---------------------------------------------------------------------------
# Controller scope: selection, maturation, persistence
# ---------------------------------------------------------------------------

def _all_db_text(db_path) -> str:
    con = sqlite3.connect(str(db_path))
    try:
        parts = []
        tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        for t in tables:
            for row in con.execute(f"SELECT * FROM {t}"):
                parts.extend(str(v) for v in row)
        return "\n".join(parts), set(tables)
    finally:
        con.close()


class TestControllerScope:
    def test_selection_with_usage(self, tmp_path, db):
        from groundcortex.controller import ControllerScope, replica_chunks
        cfg, _ = _ingest(tmp_path, db, controller={"min_access_count": 2})
        chunks = replica_chunks(MEMORY_MD)
        tea = next(i for i, c in enumerate(chunks) if c.endswith("planning meeting."))
        counts = {tea: 5}
        mgr = FakeManager(nll={"Driftwood": 3.0, "green tea": 2.0, "QX-4471": 1.0})
        ctl = ControllerScope(cfg, mgr)
        with _serve(_feed_for(MEMORY_MD, counts=counts)):
            selected = ctl.select(db, "sweep-1")
        rep = {d.experience_id: d for d in ctl.last_report.decisions}
        tea_e = _exp_by_text(db, "green tea")
        code_e = _exp_by_text(db, "QX-4471")
        drift_e = _exp_by_text(db, "Driftwood")
        assert ctl.last_report.feed["usable"] is True
        assert rep[tea_e.id].route == "weights"
        assert rep[code_e.id].route in ("retrieve", "both")
        assert rep[drift_e.id].route in ("discard", "retrieve", "weights")
        assert selected == [i for i in selected if rep[i].route in ("weights", "both")]
        assert tea_e.id in selected
        stored = db.get_control([tea_e.id, code_e.id])
        assert stored[tea_e.id]["route"] == "weights"
        assert stored[tea_e.id]["surprise"] == 2.0
        assert stored[tea_e.id]["importance"] > 0

    def test_feed_absent_proceeds_on_surprise_alone(self, tmp_path, db):
        from groundcortex.controller import ControllerScope
        cfg, _ = _ingest(tmp_path, db, controller={"budget_k": 2})
        mgr = FakeManager(nll={"Driftwood": 3.0, "green tea": 2.0, "QX-4471": 1.0})
        ctl = ControllerScope(cfg, mgr)
        with _serve("missing", status=404):
            selected = ctl.select(db, "sweep-1")
        assert ctl.last_report.feed["usable"] is False
        assert [d.route for d in ctl.last_report.decisions] == ["weights", "weights", "both"]
        # top-k by surprise (alpha only: no importance, no forgetting risk yet)
        assert selected == [_exp_by_text(db, "Driftwood").id, _exp_by_text(db, "green tea").id]

    def test_unknown_surprise_imputed_with_mean(self, tmp_path, db):
        from groundcortex.controller import ControllerScope
        cfg, _ = _ingest(tmp_path, db)
        ctl = ControllerScope(cfg, None)   # no model -> all surprise unknown
        with _serve(exc=httpx.ConnectError("down")):
            selected = ctl.select(db, "s")
        assert len(selected) == 3
        assert all(d.surprise is None and d.priority == 0.0 for d in ctl.last_report.decisions)

    def test_maturation_gate(self, tmp_path, db):
        from groundcortex.controller import ControllerScope
        from groundcortex.pipeline.models import Sweep
        cfg, _ = _ingest(tmp_path, db, controller={"maturation_cycles": 1})
        ctl = ControllerScope(cfg, FakeManager())
        with _serve(exc=httpx.ConnectError("down")):
            assert ctl.select(db, "s1") == []          # brand-new facts are immature
        assert all(not d.mature for d in ctl.last_report.decisions)
        db.create_sweep(Sweep(param_grid=[], total=0, status="complete"))  # one cycle passes
        with _serve(exc=httpx.ConnectError("down")):
            assert len(ctl.select(db, "s2")) == 3

    def test_unexpected_error_falls_back_to_default_scope(self, tmp_path, db):
        from groundcortex.controller import ControllerScope
        cfg, _ = _ingest(tmp_path, db)
        ctl = ControllerScope(cfg, FakeManager())
        with patch("groundcortex.controller.probe_surprise", side_effect=ValueError("bug")), \
             _serve(exc=httpx.ConnectError("down")):
            assert ctl.select(db, "s") is None

    def test_no_replica_chunks_written_to_db(self, tmp_path, db):
        from groundcortex.controller import ControllerScope, chunk_uid, replica_chunks
        cfg, _ = _ingest(tmp_path, db)
        _, tables_before = _all_db_text(tmp_path / "test.db")
        chunks = replica_chunks(MEMORY_MD)
        ctl = ControllerScope(cfg, FakeManager())
        with _serve(_feed_for(MEMORY_MD, counts={0: 3, 2: 4})):
            ctl.select(db, "sweep-1")
        assert ctl.last_report.feed["usable"]
        dump, tables_after = _all_db_text(tmp_path / "test.db")
        assert tables_after == tables_before
        for c in chunks:
            assert chunk_uid(c) not in dump
            if "\n" in c.strip():   # multi-line windows are not experience texts
                assert c not in dump
        assert ctl.last_report.feed["replica_fingerprint"] == LEN4_FP
        assert LEN4_FP not in dump

    def test_state_carried_across_reingestion_by_chunk_uid(self, tmp_path, db):
        from groundcortex.controller import ControllerScope
        cfg, path = _ingest(tmp_path, db)
        old = _exp_by_text(db, "green tea")
        db.upsert_control(old.id, consolidation_strength=2.0,
                          last_consolidated_at="2026-01-01T00:00:00+00:00",
                          next_review_at="2026-01-02T00:00:00+00:00")
        path.write_text(MEMORY_MD + "\n## 2026-11-02 09:00\n\nA brand new fact about lamps.\n",
                        encoding="utf-8")
        FileAdapter(cfg, db).ingest()
        new = _exp_by_text(db, "green tea")
        assert new.id != old.id and new.chunk_uid == old.chunk_uid
        ctl = ControllerScope(cfg, FakeManager())
        with _serve(exc=httpx.ConnectError("down")):
            selected = ctl.select(db, "s")
        st = db.get_control([new.id])[new.id]
        assert st["consolidation_strength"] == 2.0
        assert st["last_consolidated_at"] == "2026-01-01T00:00:00+00:00"
        d = next(d for d in ctl.last_report.decisions if d.experience_id == new.id)
        assert d.rehearsal and new.id in selected       # review was due -> rehearsal set
        assert d.forgetting_risk > 0.9

    def test_rehearsal_added_beyond_budget(self, tmp_path, db):
        from groundcortex.controller import ControllerScope
        cfg, _ = _ingest(tmp_path, db, controller={"budget_k": 1})
        due = _exp_by_text(db, "QX-4471")
        db.upsert_control(due.id, consolidation_strength=1.0,
                          last_consolidated_at=_now_z(-5 * 86400),
                          next_review_at=_now_z(-60))
        mgr = FakeManager(nll={"Driftwood": 3.0, "green tea": 2.0, "QX-4471": 0.1})
        ctl = ControllerScope(cfg, mgr)
        with _serve(exc=httpx.ConnectError("down")):
            selected = ctl.select(db, "s")
        assert set(selected) == {due.id, _exp_by_text(db, "Driftwood").id}

    def test_after_run_sm2_updates(self, tmp_path, db):
        from groundcortex.controller import ControllerScope
        cfg, _ = _ingest(tmp_path, db, controller={"sr_initial_interval": 1, "sr_ease": 2.0})
        a, b, c = db.get_training_scope()
        db.upsert_control(a.id, consolidation_strength=2.0)
        db.add_experience_evals([
            {"run_id": "run-1", "experience_id": b.id, "probe_variant": "validation",
             "passed": False, "score": 0.1, "ts": _now_z()},
        ])
        ctl = ControllerScope(cfg, FakeManager())
        ctl.after_run(db, run_id="run-1", scope_ids=[a.id, b.id], passed=True)
        st = db.get_control([a.id, b.id, c.id])
        assert st[a.id]["consolidation_strength"] == 3.0
        assert st[b.id]["consolidation_strength"] == 0.0      # lapse
        assert c.id not in st                                 # not trained: untouched
        la = datetime.fromisoformat(st[a.id]["last_consolidated_at"])
        assert datetime.fromisoformat(st[a.id]["next_review_at"]) - la == timedelta(days=4)
        assert datetime.fromisoformat(st[b.id]["next_review_at"]) - \
            datetime.fromisoformat(st[b.id]["last_consolidated_at"]) == timedelta(days=1)

    def test_after_run_no_pass_changes_nothing(self, tmp_path, db):
        from groundcortex.controller import ControllerScope
        cfg, _ = _ingest(tmp_path, db)
        a = db.get_training_scope()[0]
        ControllerScope(cfg, FakeManager()).after_run(
            db, run_id="r", scope_ids=[a.id], passed=False)
        assert db.get_control([a.id]) == {}


# ---------------------------------------------------------------------------
# End-to-end through run_consolidation (trainer mocked)
# ---------------------------------------------------------------------------

def _patch_trainer(adapter_path):
    from pathlib import Path
    Path(adapter_path).mkdir(parents=True, exist_ok=True)
    instance = MagicMock()
    instance.train.return_value = adapter_path
    return patch("groundcortex.sweep.create_trainer", return_value=instance), instance


class TestRunConsolidationWithController:
    def test_trains_selected_subset_and_updates_sr(self, tmp_path, db):
        from groundcortex.consolidator import run_consolidation
        cfg, _ = _write_and_cfg(tmp_path, controller={"budget_k": 2})
        mgr = FakeManager(nll={"Driftwood": 3.0, "green tea": 2.0, "QX-4471": 1.0})
        ctx, trainer = _patch_trainer(str(tmp_path / "adapters" / "t0"))
        with ctx, _serve(exc=httpx.ConnectError("down")):
            result = _run(run_consolidation("mcp", db, cfg, mgr))
        assert result["status"] == "complete"
        assert result["scope"] == {"strategy": "controller", "experiences": 2}
        dataset = trainer.train.call_args.args[0]
        assert len(dataset) == 2 * 5 + 19
        texts = json.dumps(list(dataset))
        assert "Driftwood" in texts and "green tea" in texts and "QX-4471" not in texts
        run = db.get_run_by_version(result["version"])
        assert set(run.experience_ids) == {_exp_by_text(db, "Driftwood").id,
                                           _exp_by_text(db, "green tea").id}
        # every pending experience was processed (examples cached) even if not selected
        assert db.count_pending() == 0
        code = _exp_by_text(db, "QX-4471")
        assert len(db.get_latest_training_examples([code.id])) == 5
        st = db.get_control(run.experience_ids)
        assert all(s["last_consolidated_at"] and s["consolidation_strength"] == 1.0
                   for s in st.values())

    def test_feed_mismatch_proceeds_on_surprise(self, tmp_path, db):
        from groundcortex.consolidator import run_consolidation
        cfg, _ = _write_and_cfg(tmp_path)
        ctx, trainer = _patch_trainer(str(tmp_path / "adapters" / "t0"))
        feed = _feed_for(MEMORY_MD, counts={0: 9}, chunk_fingerprint="f" * 64)
        with ctx, _serve(feed):
            result = _run(run_consolidation("mcp", db, cfg, FakeManager()))
        assert result["status"] == "complete"
        trainer.train.assert_called_once()
        routes = {r["route"] for r in db.get_control([e.id for e in db.get_training_scope()]).values()}
        assert routes <= {"weights", "both"}

    def test_feed_unreachable_proceeds_on_surprise(self, tmp_path, db):
        from groundcortex.consolidator import run_consolidation
        cfg, _ = _write_and_cfg(tmp_path)
        ctx, trainer = _patch_trainer(str(tmp_path / "adapters" / "t0"))
        with ctx, _serve(exc=httpx.ConnectError("refused")):
            result = _run(run_consolidation("mcp", db, cfg, FakeManager()))
        assert result["status"] == "complete"
        assert result["scope"]["experiences"] == 3

    def test_empty_selection_skips_training(self, tmp_path, db):
        from groundcortex.consolidator import run_consolidation
        cfg, _ = _write_and_cfg(tmp_path, controller={"maturation_cycles": 3})
        ctx, trainer = _patch_trainer(str(tmp_path / "adapters" / "t0"))
        with ctx, _serve(exc=httpx.ConnectError("down")):
            result = _run(run_consolidation("mcp", db, cfg, FakeManager()))
        assert result["status"] == "skipped" and result["reason"] == "empty_scope"
        trainer.train.assert_not_called()
        assert db.count_cycles_since("") == 1     # the cycle is still recorded
        assert db.count_pending() == 3            # nothing consumed

    def test_experience_evals_logged_for_winner(self, tmp_path, db):
        from groundcortex.consolidator import run_consolidation
        from groundcortex.evaluation.evaluator import EvaluationResult
        cfg, _ = _write_and_cfg(tmp_path, eval_enabled=True)
        ctx, _ = _patch_trainer(str(tmp_path / "adapters" / "t0"))

        def fake_eval(adapter_path, version, experience_ids, db_, mgr, config):
            return EvaluationResult(True, 1.0, 1.0, len(experience_ids), 0, probes=[
                {"experience_id": i, "probe_variant": "validation", "passed": True, "score": 1.0}
                for i in experience_ids
            ])

        with ctx, _serve(exc=httpx.ConnectError("down")), \
             patch("groundcortex.evaluation.evaluator.evaluate_adapter", side_effect=fake_eval):
            result = _run(run_consolidation("mcp", db, cfg, FakeManager()))
        rows = db.get_experience_evals(run_id=result["run_id"])
        assert len(rows) == 3 and all(r["passed"] == 1 for r in rows)


def _write_and_cfg(tmp_path, **kw):
    path = _write_source(tmp_path)
    return _cfg(tmp_path, source_paths=[path], **kw), path


# ---------------------------------------------------------------------------
# Per-fact churn: uid age, in-place edits, volatility window
# ---------------------------------------------------------------------------

EDITED = MEMORY_MD.replace("green tea over coffee", "black coffee over tea")


def _reingest(cfg, db, path, text):
    path.write_bytes(text.encode("utf-8"))
    FileAdapter(cfg, db).ingest()


def _cycle(db):
    """Record one consolidation cycle (a sweeps row), as a run would."""
    from groundcortex.pipeline.models import Sweep
    db.create_sweep(Sweep(param_grid=[], total=0, status="complete"))


class TestChurn:
    def test_in_place_edit_counts_for_that_slot_only(self, tmp_path, db):
        from groundcortex.controller import slot_edit_times
        cfg, path = _ingest(tmp_path, db)
        _reingest(cfg, db, path, EDITED)
        times = slot_edit_times(db.get_source_history(f"file:{path}"))
        by_text = {e.raw_content.split("\n")[-1][:10]: len(times[e.id])
                   for e in db.get_training_scope()}
        assert by_text == {"The resear": 0, "Mara prefe": 1, "The badge ": 0}

    def test_append_and_shift_are_not_edits(self, tmp_path, db):
        from groundcortex.controller import slot_edit_times
        cfg, path = _ingest(tmp_path, db)
        appended = MEMORY_MD + "\n## 2026-11-01 10:10\n\nThe lab kettle is broken again this week.\n"
        _reingest(cfg, db, path, appended)        # same heading as the badge entry: ordinal 1
        # delete the first entry under that heading: the kettle fact shifts to ordinal 0
        deleted = appended.replace(
            "## 2026-11-01 10:10\n\nThe badge code for the north door is QX-4471.\n\n", "")
        assert deleted.count("## 2026-11-01 10:10") == 1
        _reingest(cfg, db, path, deleted)
        times = slot_edit_times(db.get_source_history(f"file:{path}"))
        assert all(v == [] for v in times.values())

    def test_two_edits_make_fact_volatile_until_window_passes(self, tmp_path, db):
        from groundcortex.controller import ControllerScope
        cfg, path = _ingest(tmp_path, db, controller={"volatility_window": 2,
                                                      "volatility_min_edits": 2})
        ctl = ControllerScope(cfg, FakeManager())

        def decide():
            with _serve(exc=httpx.ConnectError("down")):
                ctl.select(db, "s")
            _cycle(db)
            return {d.experience_id: d for d in ctl.last_report.decisions}

        decide()                                                   # cycle 1
        _reingest(cfg, db, path, EDITED)
        d = decide()                                               # cycle 2: one edit
        tea = _exp_by_text(db, "coffee over tea")
        assert (d[tea.id].slot_edits, d[tea.id].volatile, d[tea.id].route) == (1, False, "weights")
        assert d[tea.id].uid_age == 0
        _reingest(cfg, db, path, MEMORY_MD.replace("green tea over coffee", "oolong over coffee"))
        d = decide()                                               # cycle 3: second edit
        tea = _exp_by_text(db, "oolong")
        assert (d[tea.id].slot_edits, d[tea.id].volatile, d[tea.id].route) == (2, True, "retrieve")
        assert tea.id not in ctl.last_report.selected_ids
        drift = _exp_by_text(db, "Driftwood")
        assert d[drift.id].uid_age == 2 and d[drift.id].route == "weights"
        d = decide()                                               # cycle 4: no edits
        assert (d[tea.id].slot_edits, d[tea.id].volatile) == (1, False)   # cycle-2 edit aged out
        assert d[tea.id].uid_age == 1

    def test_maturation_uses_uid_age(self, tmp_path, db):
        from groundcortex.controller import ControllerScope
        cfg, path = _ingest(tmp_path, db, controller={"maturation_cycles": 1})
        ctl = ControllerScope(cfg, FakeManager())
        with _serve(exc=httpx.ConnectError("down")):
            assert ctl.select(db, "s1") == []
        _cycle(db)
        _reingest(cfg, db, path, EDITED)            # edited fact: new text, age 0 again
        with _serve(exc=httpx.ConnectError("down")):
            selected = ctl.select(db, "s2")
        tea = _exp_by_text(db, "coffee over tea")
        assert len(selected) == 2 and tea.id not in selected


class TestRunsWithoutPending:
    def test_unchanged_scope_skips_training_and_records_cycle(self, tmp_path, db):
        from groundcortex.consolidator import run_consolidation
        cfg, _ = _write_and_cfg(tmp_path)
        ctx, trainer = _patch_trainer(str(tmp_path / "adapters" / "t0"))
        with ctx, _serve(exc=httpx.ConnectError("down")):
            first = _run(run_consolidation("mcp", db, cfg, FakeManager()))
            second = _run(run_consolidation("mcp", db, cfg, FakeManager()))
        assert first["status"] == "complete"
        assert second == {"status": "skipped", "reason": "scope_unchanged",
                          "new_experiences": 0, "total_pending": 0}
        trainer.train.assert_called_once()
        assert db.count_cycles_since("") == 2

    def test_matured_facts_train_without_new_pending(self, tmp_path, db):
        from groundcortex.consolidator import run_consolidation
        cfg, _ = _write_and_cfg(tmp_path, controller={"maturation_cycles": 1, "budget_k": 50})
        ctx, trainer = _patch_trainer(str(tmp_path / "adapters" / "t0"))
        with ctx, _serve(exc=httpx.ConnectError("down")):
            r1 = _run(run_consolidation("mcp", db, cfg, FakeManager()))
            r2 = _run(run_consolidation("mcp", db, cfg, FakeManager()))
            r3 = _run(run_consolidation("mcp", db, cfg, FakeManager()))
        assert r1["reason"] == "empty_scope"        # all brand new: immature
        assert r2["status"] == "complete" and r2["scope"]["experiences"] == 3
        assert r3["reason"] == "scope_unchanged"
        trainer.train.assert_called_once()

    def test_changed_selection_trains_without_pending(self, tmp_path, db):
        from groundcortex.consolidator import run_consolidation
        cfg, _ = _write_and_cfg(tmp_path, controller={"budget_k": 2})
        ctx, trainer = _patch_trainer(str(tmp_path / "adapters" / "t0"))
        with ctx, _serve(exc=httpx.ConnectError("down")):
            _run(run_consolidation("mcp", db, cfg, FakeManager(nll={"Driftwood": 3, "green": 2})))
            r = _run(run_consolidation("mcp", db, cfg, FakeManager(nll={"QX-4471": 9})))
        assert r["status"] == "complete"
        assert trainer.train.call_count == 2
        assert _exp_by_text(db, "QX-4471").id in db.get_run_by_version(r["version"]).experience_ids
