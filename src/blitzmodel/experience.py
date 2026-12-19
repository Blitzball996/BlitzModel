"""Object-scoped episodic memory and low-data, reversible probability corrections."""
from __future__ import annotations

from contextlib import closing
import json
import math
import sqlite3
from pathlib import Path
import time
import uuid


class ExperienceStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS experiences(
                    id TEXT PRIMARY KEY, namespace TEXT NOT NULL, object_id TEXT NOT NULL,
                    observation TEXT NOT NULL, actions TEXT NOT NULL, result REAL NOT NULL,
                    evidence TEXT NOT NULL, recorded INTEGER NOT NULL, replaces TEXT UNIQUE,
                    FOREIGN KEY(replaces) REFERENCES experiences(id));
                CREATE INDEX IF NOT EXISTS lookup ON experiences(namespace, object_id, actions, recorded);
                CREATE TABLE IF NOT EXISTS withdrawals(
                    id TEXT PRIMARY KEY REFERENCES experiences(id), recorded INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS knowledge(
                    namespace TEXT NOT NULL, object_id TEXT NOT NULL, field TEXT NOT NULL,
                    value TEXT NOT NULL, source TEXT NOT NULL, revision INTEGER NOT NULL,
                    PRIMARY KEY(namespace, object_id, field));
            """)

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.execute("PRAGMA foreign_keys=ON")
        db.row_factory = sqlite3.Row
        return db

    def remember(self, namespace, object_id, field, value, source):
        if not all(s.strip() for s in (namespace, object_id, field, value, source)):
            raise ValueError("knowledge requires scope, value and provenance")
        with closing(self._connect()) as db, db:
            db.execute("""INSERT INTO knowledge VALUES (?,?,?,?,?,1)
                       ON CONFLICT(namespace,object_id,field) DO UPDATE SET
                       value=excluded.value,source=excluded.source,revision=knowledge.revision+1""",
                       (namespace, object_id, field, value, source))

    def facts(self, namespace, object_id):
        with closing(self._connect()) as db:
            return [dict(r) for r in db.execute(
                "SELECT field,value,source,revision FROM knowledge WHERE namespace=? AND object_id=? ORDER BY field",
                (namespace, object_id))]

    def record(self, namespace, object_id, observation, actions, result, evidence, replaces=None,
               *, trial=None):
        """Optional named trials enforce one contribution per user-supplied evidence ID."""
        if trial not in (None, "add", "correct", "withdraw") or (trial and replaces is not None):
            raise ValueError("invalid trial operation")
        if (not all(s.strip() for s in (namespace, object_id, evidence))
                or (trial != "withdraw" and not 0 <= result <= 1)
                or not len(actions) or any(type(a) is not int or a < 0 for a in actions)
                or not len(observation) or not all(math.isfinite(n) for n in observation)):
            raise ValueError("invalid observation, actions or feedback")
        key = uuid.uuid4().hex
        obs = json.dumps(list(map(float, observation)))
        act = json.dumps(list(actions))
        with closing(self._connect()) as db, db:
            if trial:
                db.execute("BEGIN IMMEDIATE")
                current = db.execute("""SELECT id, observation, actions FROM experiences AS e
                    WHERE namespace=? AND object_id=? AND evidence=? AND NOT EXISTS
                    (SELECT 1 FROM experiences WHERE replaces=e.id) AND NOT EXISTS
                    (SELECT 1 FROM withdrawals WHERE id=e.id)""", (namespace, object_id, evidence)).fetchall()
                if trial == "add":
                    if current:
                        raise ValueError("该实验编号已记录，请使用更正或另选编号。")
                else:
                    if len(current) != 1 or current[0]["observation"] != obs or current[0]["actions"] != act:
                        raise ValueError("没有找到唯一匹配当前杯子条件、动作和编号的有效记录。")
                    replaces = current[0]["id"]
                    if trial == "withdraw":
                        db.execute("INSERT INTO withdrawals VALUES (?,?)", (replaces, time.time_ns()))
                        return replaces
            if replaces is not None and not db.execute(
                    """SELECT id FROM experiences WHERE id=? AND namespace=? AND object_id=?
                    AND observation=? AND actions=? AND id NOT IN (SELECT id FROM withdrawals)""",
                    (replaces, namespace, object_id, obs, act)).fetchone():
                raise ValueError("correction must refer to the exact experience in this scope")
            db.execute("INSERT INTO experiences VALUES (?,?,?,?,?,?,?,?,?)",
                       (key, namespace, object_id, obs, act, result, evidence, time.time_ns(), replaces))
        return key

    def adapt(self, namespace, object_id, observation, actions, prior, strength=2., bandwidth=0.25, limit=32):
        if not 0 <= prior <= 1 or strength <= 0 or bandwidth <= 0 or not 1 <= limit <= 1024:
            raise ValueError("invalid prior or retrieval parameters")
        if not all(math.isfinite(x) for x in (*observation, strength, bandwidth)):
            raise ValueError("nonfinite query")
        with closing(self._connect()) as db:
            rows = db.execute("""SELECT observation,result,id FROM experiences AS e
                WHERE namespace=? AND object_id=? AND actions=? AND NOT EXISTS
                (SELECT 1 FROM experiences WHERE replaces=e.id) AND NOT EXISTS
                (SELECT 1 FROM withdrawals WHERE id=e.id) ORDER BY recorded DESC LIMIT ?""",
                (namespace, object_id, json.dumps(list(actions)), limit)).fetchall()
        value, mass = prior * strength, strength
        used = []
        for row in rows:
            other = json.loads(row["observation"])
            if len(other) != len(observation):
                continue
            d = math.dist(other, observation)
            if d > bandwidth * 3:
                continue
            weight = math.exp(-0.5 * (d / bandwidth) ** 2)
            value += weight * row["result"]
            mass += weight
            used.append(row["id"])
        return value / mass, used
