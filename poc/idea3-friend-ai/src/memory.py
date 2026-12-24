"""3-Layer Memory Store (SQLite) with Ebbinghaus forgetting curve & fuzzy compression.

Layers:
1. Core Memory (core_memories): User name, favorites, important promises. Never decays.
2. Fact Memory (fact_memories): Everyday events & taught knowledge. Decays via
   S(t) = S_0 * exp(-dt / tau). When strength enters the middle zone, returns a
   compressed fuzzy summary instead of full detail.
3. Inside Joke Memory (joke_memories): Shared jokes / funny wrong guesses.
   Prioritized in playful mode so ignorance turns into shared humor.
"""

from __future__ import annotations

import math
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

FactStatus = Literal["clear", "fuzzy", "forgotten"]


@dataclass
class CoreMemoryItem:
    id: int
    key: str
    value: str
    category: str
    updated_at: float


@dataclass
class FactMemoryItem:
    id: int
    topic: str
    detail: str
    fuzzy_summary: str
    strength: float
    status: FactStatus
    tau_hours: float
    recall_count: int
    last_accessed_at: float


@dataclass
class JokeMemoryItem:
    id: int
    trigger_word: str
    joke_premise: str
    origin_quote: str
    laugh_score: int
    used_count: int


class ThreeLayerMemory:
    """SQLite-backed 3-layer memory with controllable virtual clock for PoC demos."""

    CLEAR_THRESHOLD = 0.55
    FUZZY_THRESHOLD = 0.20
    DEFAULT_TAU_HOURS = 24.0
    REINFORCE_TAU_MULTIPLIER = 1.6

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self.virtual_offset_hours: float = 0.0
        self._init_schema()

    def _init_schema(self) -> None:
        with self.conn:
            self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS core_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    key TEXT UNIQUE NOT NULL,
                    value TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'general',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS fact_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    topic TEXT NOT NULL,
                    detail TEXT NOT NULL,
                    fuzzy_summary TEXT NOT NULL,
                    s0 REAL NOT NULL DEFAULT 1.0,
                    tau_hours REAL NOT NULL DEFAULT 24.0,
                    recall_count INTEGER NOT NULL DEFAULT 1,
                    created_at REAL NOT NULL,
                    last_accessed_at REAL NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_fact_topic ON fact_memories(topic);

                CREATE TABLE IF NOT EXISTS joke_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    trigger_word TEXT NOT NULL,
                    joke_premise TEXT NOT NULL,
                    origin_quote TEXT NOT NULL DEFAULT '',
                    laugh_score INTEGER NOT NULL DEFAULT 1,
                    used_count INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    last_used_at REAL NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_joke_trigger ON joke_memories(trigger_word);

                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )
            row = self.conn.execute(
                "SELECT value FROM meta WHERE key = 'virtual_offset_hours'"
            ).fetchone()
            if row is not None:
                self.virtual_offset_hours = float(row["value"])

    def close(self) -> None:
        self.conn.close()

    def now(self) -> float:
        """Current timestamp including simulated time offset."""
        return time.time() + self.virtual_offset_hours * 3600.0

    def advance_time(self, hours: float) -> float:
        """Advance simulated clock by `hours` (for testing/demoing forgetting curve)."""
        if not math.isfinite(hours) or hours < 0:
            raise ValueError(f"hours must be a finite non-negative number, got {hours!r}")
        self.virtual_offset_hours += hours
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO meta(key, value) VALUES('virtual_offset_hours', ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (str(self.virtual_offset_hours),),
            )
        return self.virtual_offset_hours

    def reset_all(self) -> None:
        """Clear all memories and reset simulated clock."""
        self.virtual_offset_hours = 0.0
        with self.conn:
            self.conn.executescript(
                """
                DELETE FROM core_memories;
                DELETE FROM fact_memories;
                DELETE FROM joke_memories;
                DELETE FROM meta;
                """
            )

    # ------------------------------------------------------------------
    # Layer 1: Core Memories (never decay)
    # ------------------------------------------------------------------
    def upsert_core(self, key: str, value: str, category: str = "general") -> None:
        ts = self.now()
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO core_memories(key, value, category, created_at, updated_at)
                VALUES(?, ?, ?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    category = excluded.category,
                    updated_at = excluded.updated_at
                """,
                (key.strip(), value.strip(), category, ts, ts),
            )

    def get_all_core(self) -> list[CoreMemoryItem]:
        rows = self.conn.execute(
            "SELECT id, key, value, category, updated_at FROM core_memories ORDER BY updated_at DESC"
        ).fetchall()
        return [
            CoreMemoryItem(
                id=r["id"],
                key=r["key"],
                value=r["value"],
                category=r["category"],
                updated_at=r["updated_at"],
            )
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Layer 2: Fact Memories (forgetting curve + fuzzy compression)
    # ------------------------------------------------------------------
    @classmethod
    def compute_strength(
        cls, s0: float, tau_hours: float, elapsed_hours: float
    ) -> tuple[float, FactStatus]:
        dt = max(0.0, elapsed_hours)
        tau = max(0.1, tau_hours)
        strength = s0 * math.exp(-dt / tau)
        if strength >= cls.CLEAR_THRESHOLD:
            status: FactStatus = "clear"
        elif strength >= cls.FUZZY_THRESHOLD:
            status = "fuzzy"
        else:
            status = "forgotten"
        return strength, status

    def add_or_update_fact(
        self,
        topic: str,
        detail: str,
        fuzzy_summary: str,
        tau_hours: float = DEFAULT_TAU_HOURS,
    ) -> int:
        ts = self.now()
        norm_topic = topic.strip()
        existing = self.conn.execute(
            "SELECT id, tau_hours, recall_count FROM fact_memories WHERE topic = ? ORDER BY id DESC LIMIT 1",
            (norm_topic,),
        ).fetchone()
        with self.conn:
            if existing is not None:
                new_tau = min(24.0 * 30.0, existing["tau_hours"] * self.REINFORCE_TAU_MULTIPLIER)
                new_count = existing["recall_count"] + 1
                self.conn.execute(
                    """
                    UPDATE fact_memories
                    SET detail = ?, fuzzy_summary = ?, s0 = 1.0, tau_hours = ?,
                        recall_count = ?, last_accessed_at = ?
                    WHERE id = ?
                    """,
                    (detail.strip(), fuzzy_summary.strip(), new_tau, new_count, ts, existing["id"]),
                )
                return int(existing["id"])
            cur = self.conn.execute(
                """
                INSERT INTO fact_memories(
                    topic, detail, fuzzy_summary, s0, tau_hours, recall_count, created_at, last_accessed_at
                )
                VALUES(?, ?, ?, 1.0, ?, 1, ?, ?)
                """,
                (norm_topic, detail.strip(), fuzzy_summary.strip(), tau_hours, ts, ts),
            )
            return int(cur.lastrowid)

    def _row_to_fact(self, row: sqlite3.Row, now_ts: float) -> FactMemoryItem:
        elapsed_h = (now_ts - float(row["last_accessed_at"])) / 3600.0
        strength, status = self.compute_strength(
            float(row["s0"]), float(row["tau_hours"]), elapsed_h
        )
        return FactMemoryItem(
            id=int(row["id"]),
            topic=row["topic"],
            detail=row["detail"],
            fuzzy_summary=row["fuzzy_summary"],
            strength=strength,
            status=status,
            tau_hours=float(row["tau_hours"]),
            recall_count=int(row["recall_count"]),
            last_accessed_at=float(row["last_accessed_at"]),
        )

    def get_all_facts(self, include_forgotten: bool = False) -> list[FactMemoryItem]:
        now_ts = self.now()
        rows = self.conn.execute(
            "SELECT * FROM fact_memories ORDER BY last_accessed_at DESC"
        ).fetchall()
        items = [self._row_to_fact(r, now_ts) for r in rows]
        if not include_forgotten:
            items = [i for i in items if i.status != "forgotten"]
        return items

    def search_facts(
        self,
        query_text: str,
        keywords: list[str] | None = None,
        reinforce: bool = True,
        exclude_reinforce_ids: set[int] | None = None,
    ) -> list[FactMemoryItem]:
        """Find relevant non-forgotten facts matching query or extracted keywords."""
        all_facts = self.get_all_facts(include_forgotten=False)
        terms = [t for t in (keywords or []) if len(t) >= 2]
        matched: list[FactMemoryItem] = []

        for item in all_facts:
            haystack = f"{item.topic} {item.detail} {item.fuzzy_summary}"
            if item.topic in query_text or any(t in haystack for t in terms):
                matched.append(item)

        if reinforce and matched:
            ts = self.now()
            excluded = exclude_reinforce_ids or set()
            with self.conn:
                for item in matched:
                    if item.id in excluded:
                        continue
                    # Only reinforce if it wasn't already super fuzzy; fuzzy recalls stabilize slightly
                    if item.status == "clear":
                        new_tau = min(
                            24.0 * 30.0, item.tau_hours * self.REINFORCE_TAU_MULTIPLIER
                        )
                        self.conn.execute(
                            """
                            UPDATE fact_memories
                            SET tau_hours = ?, recall_count = recall_count + 1, last_accessed_at = ?
                            WHERE id = ?
                            """,
                            (new_tau, ts, item.id),
                        )

        return matched

    def has_clear_fact_for(self, concept: str) -> bool:
        for item in self.get_all_facts(include_forgotten=False):
            if item.status == "clear" and (
                concept == item.topic or concept in item.topic or concept in item.detail
            ):
                return True
        return False

    # ------------------------------------------------------------------
    # Layer 3: Inside Joke Memories (high priority in playful mode)
    # ------------------------------------------------------------------
    def add_or_boost_joke(
        self, trigger_word: str, joke_premise: str, origin_quote: str = ""
    ) -> int:
        ts = self.now()
        norm_trigger = trigger_word.strip()
        existing = self.conn.execute(
            "SELECT id, laugh_score FROM joke_memories WHERE trigger_word = ? ORDER BY id DESC LIMIT 1",
            (norm_trigger,),
        ).fetchone()
        with self.conn:
            if existing is not None:
                self.conn.execute(
                    """
                    UPDATE joke_memories
                    SET joke_premise = ?, laugh_score = laugh_score + 1, last_used_at = ?
                    WHERE id = ?
                    """,
                    (joke_premise.strip(), ts, existing["id"]),
                )
                return int(existing["id"])
            cur = self.conn.execute(
                """
                INSERT INTO joke_memories(
                    trigger_word, joke_premise, origin_quote, laugh_score, used_count, created_at, last_used_at
                )
                VALUES(?, ?, ?, 1, 0, ?, ?)
                """,
                (norm_trigger, joke_premise.strip(), origin_quote.strip(), ts, ts),
            )
            return int(cur.lastrowid)

    def get_all_jokes(self) -> list[JokeMemoryItem]:
        rows = self.conn.execute(
            "SELECT * FROM joke_memories ORDER BY laugh_score DESC, last_used_at DESC"
        ).fetchall()
        return [
            JokeMemoryItem(
                id=int(r["id"]),
                trigger_word=r["trigger_word"],
                joke_premise=r["joke_premise"],
                origin_quote=r["origin_quote"],
                laugh_score=int(r["laugh_score"]),
                used_count=int(r["used_count"]),
            )
            for r in rows
        ]

    def search_jokes(
        self, query_text: str, keywords: list[str] | None = None, playful: bool = False
    ) -> list[JokeMemoryItem]:
        jokes = self.get_all_jokes()
        terms = [t for t in (keywords or []) if len(t) >= 2]
        matched = [
            j
            for j in jokes
            if j.trigger_word in query_text
            or any(t in j.trigger_word or t in j.joke_premise for t in terms)
        ]
        if not matched and playful and jokes:
            # In playful mode, surface top inside joke as an optional callback
            return jokes[:1]
        return matched

    def mark_joke_used(self, joke_id: int) -> None:
        ts = self.now()
        with self.conn:
            self.conn.execute(
                "UPDATE joke_memories SET used_count = used_count + 1, last_used_at = ? WHERE id = ?",
                (ts, joke_id),
            )
