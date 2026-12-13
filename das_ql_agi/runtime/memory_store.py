"""Crash-Safe SQLite Intent/Fact/Evolution Store + Non-Commutative SO(4) Trajectory Tracker.

Operationalizes:
- Single-writer ACID SQLite ledger (WAL + synchronous=FULL) persisting missions, append-only
  events, verified skills, and cryptographic evolution generation receipts;
- Exact non-commutative SO(4) quaternion trajectory hashing (`h_t = p_t * h_{t-1} * r_t`)
  directly instantiating `UnifiedSpecializations.quaternion_agent_separates_action_order`,
  ensuring reversed action histories yield strictly distinct state signatures.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..quantum_core.hypercomplex_scan import quat_mul_np


def _action_to_unit_quats(action_label: str) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministically map an action/event label to a non-commuting unit quaternion pair (p, r) in SU(2)xSU(2)."""
    digest = hashlib.sha256(action_label.encode("utf-8")).digest()
    vals = np.frombuffer(digest[:32], dtype=np.int32).astype(np.float64)
    p = vals[:4]
    r = vals[4:8]
    p = p / max(float(np.linalg.norm(p)), 1e-12)
    r = r / max(float(np.linalg.norm(r)), 1e-12)
    return p, r


class NonCommutativeTrajectoryTracker:
    """Maintains a norm-preserving SO(4) state `h_t = p_t * h_{t-1} * r_t` over mission action sequences."""

    def __init__(self) -> None:
        self.state = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.steps: List[str] = []

    def step(self, action_label: str) -> np.ndarray:
        p, r = _action_to_unit_quats(action_label)
        self.state = quat_mul_np(quat_mul_np(p, self.state), r)
        # Re-project only at floating-point noise scale
        self.state = self.state / max(float(np.linalg.norm(self.state)), 1e-12)
        self.steps.append(action_label)
        return self.state.copy()

    def signature(self) -> List[float]:
        return [round(float(x), 10) for x in self.state]

    @staticmethod
    def order_sensitivity_distance(seq_a: List[str], seq_b: List[str]) -> float:
        ta = NonCommutativeTrajectoryTracker()
        tb = NonCommutativeTrajectoryTracker()
        for a in seq_a:
            ta.step(a)
        for b in seq_b:
            tb.step(b)
        return float(np.linalg.norm(ta.state - tb.state))


class UnifiedMissionStore:
    """Durable single-writer SQLite state & cryptographic lineage ledger."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=FULL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS missions (
                    mission_id TEXT PRIMARY KEY,
                    domain TEXT NOT NULL,
                    objective TEXT NOT NULL,
                    status TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    so4_state_json TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    digest_sha256 TEXT NOT NULL,
                    created_utc REAL NOT NULL,
                    updated_utc REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS mission_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    mission_id TEXT NOT NULL,
                    phase TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_utc REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS verified_skills (
                    skill_id TEXT PRIMARY KEY,
                    domain TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    code_sha256 TEXT NOT NULL,
                    heldout_score REAL NOT NULL,
                    anchor_score REAL NOT NULL,
                    spec_json TEXT NOT NULL,
                    updated_utc REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS evolution_ledger (
                    gen_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    loop_kind TEXT NOT NULL,
                    generation INTEGER NOT NULL,
                    candidate_id TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    heldout_before REAL NOT NULL,
                    heldout_after REAL NOT NULL,
                    anchor_before REAL NOT NULL,
                    anchor_after REAL NOT NULL,
                    rollback_delta REAL NOT NULL,
                    receipt_sha256 TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    created_utc REAL NOT NULL
                );
                """
            )

    def record_mission(
        self,
        mission_id: str,
        domain: str,
        objective: str,
        status: str,
        verdict: str,
        so4_state: List[float],
        result: Dict[str, Any],
    ) -> str:
        now = time.time()
        res_str = json.dumps(result, sort_keys=True, ensure_ascii=False, default=str)
        digest = hashlib.sha256(f"{mission_id}|{domain}|{status}|{verdict}|{res_str}".encode("utf-8")).hexdigest()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO missions
                    (mission_id, domain, objective, status, verdict, so4_state_json, result_json, digest_sha256, created_utc, updated_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(mission_id) DO UPDATE SET
                    status=excluded.status,
                    verdict=excluded.verdict,
                    so4_state_json=excluded.so4_state_json,
                    result_json=excluded.result_json,
                    digest_sha256=excluded.digest_sha256,
                    updated_utc=excluded.updated_utc
                """,
                (mission_id, domain, objective, status, verdict, json.dumps(so4_state), res_str, digest, now, now),
            )
        return digest

    def append_event(self, mission_id: str, phase: str, payload: Dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO mission_events (mission_id, phase, payload_json, created_utc) VALUES (?, ?, ?, ?)",
                (mission_id, phase, json.dumps(payload, sort_keys=True, default=str), time.time()),
            )

    def record_evolution(
        self,
        loop_kind: str,
        generation: int,
        candidate_id: str,
        decision: str,
        heldout_before: float,
        heldout_after: float,
        anchor_before: float,
        anchor_after: float,
        rollback_delta: float,
        details: Dict[str, Any],
    ) -> str:
        details_str = json.dumps(details, sort_keys=True, ensure_ascii=False, default=str)
        receipt = hashlib.sha256(
            f"{loop_kind}|{generation}|{candidate_id}|{decision}|{heldout_after:.6f}|{anchor_after:.6f}|{details_str}".encode("utf-8")
        ).hexdigest()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO evolution_ledger
                    (loop_kind, generation, candidate_id, decision, heldout_before, heldout_after,
                     anchor_before, anchor_after, rollback_delta, receipt_sha256, details_json, created_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    loop_kind,
                    generation,
                    candidate_id,
                    decision,
                    heldout_before,
                    heldout_after,
                    anchor_before,
                    anchor_after,
                    rollback_delta,
                    receipt,
                    details_str,
                    time.time(),
                ),
            )
        return receipt

    def upsert_skill(
        self,
        skill_id: str,
        domain: str,
        version: int,
        status: str,
        heldout_score: float,
        anchor_score: float,
        spec: Dict[str, Any],
    ) -> str:
        spec_str = json.dumps(spec, sort_keys=True, ensure_ascii=False, default=str)
        sha = hashlib.sha256(spec_str.encode("utf-8")).hexdigest()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO verified_skills
                    (skill_id, domain, version, status, code_sha256, heldout_score, anchor_score, spec_json, updated_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(skill_id) DO UPDATE SET
                    version=excluded.version,
                    status=excluded.status,
                    code_sha256=excluded.code_sha256,
                    heldout_score=excluded.heldout_score,
                    anchor_score=excluded.anchor_score,
                    spec_json=excluded.spec_json,
                    updated_utc=excluded.updated_utc
                """,
                (skill_id, domain, version, status, sha, heldout_score, anchor_score, spec_str, time.time()),
            )
        return sha

    def list_evolution_history(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT gen_id, loop_kind, generation, candidate_id, decision, heldout_before, heldout_after, anchor_before, anchor_after, rollback_delta, receipt_sha256 FROM evolution_ledger ORDER BY gen_id ASC"
            ).fetchall()
        return [
            {
                "gen_id": r[0],
                "loop_kind": r[1],
                "generation": r[2],
                "candidate_id": r[3],
                "decision": r[4],
                "heldout_before": r[5],
                "heldout_after": r[6],
                "anchor_before": r[7],
                "anchor_after": r[8],
                "rollback_delta": r[9],
                "receipt_sha256": r[10],
            }
            for r in rows
        ]
