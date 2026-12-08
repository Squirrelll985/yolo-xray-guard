from __future__ import annotations

import csv
import json
import sqlite3
from datetime import datetime
from pathlib import Path

from .config import DB_PATH, RECORD_DIR


class RecordStore:
    def __init__(self, db_path: Path = DB_PATH, record_dir: Path = RECORD_DIR):
        self.db_path = Path(db_path)
        self.record_dir = Path(record_dir)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.record_dir.mkdir(parents=True, exist_ok=True)
        self._init()

    def _conn(self):
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def _init(self):
        with self._conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    source TEXT,
                    model TEXT,
                    total INTEGER DEFAULT 0,
                    classes TEXT,
                    max_conf REAL DEFAULT 0,
                    elapsed_ms REAL DEFAULT 0,
                    snapshot TEXT
                )
                """
            )

    def add(self, mode, source, model, detections, elapsed_ms, snapshot=None):
        counts = {}
        max_conf = 0.0
        for d in detections:
            counts[d.class_cn] = counts.get(d.class_cn, 0) + 1
            max_conf = max(max_conf, d.confidence)
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._conn() as conn:
            cur = conn.execute(
                "INSERT INTO records(ts,mode,source,model,total,classes,max_conf,elapsed_ms,snapshot) VALUES(?,?,?,?,?,?,?,?,?)",
                (ts, mode, str(source), model, len(detections), json.dumps(counts, ensure_ascii=False), max_conf, float(elapsed_ms), str(snapshot or "")),
            )
            return cur.lastrowid, ts

    def list(self, mode=None, keyword=None, limit=300):
        sql = "SELECT * FROM records WHERE 1=1"
        args = []
        if mode and mode != "全部":
            sql += " AND mode=?"
            args.append(mode)
        if keyword:
            sql += " AND (source LIKE ? OR classes LIKE ? OR model LIKE ?)"
            args.extend([f"%{keyword}%"] * 3)
        sql += " ORDER BY id DESC LIMIT ?"
        args.append(int(limit))
        with self._conn() as conn:
            return [dict(r) for r in conn.execute(sql, args).fetchall()]

    def delete(self, record_id):
        with self._conn() as conn:
            conn.execute("DELETE FROM records WHERE id=?", (record_id,))

    def clear(self):
        with self._conn() as conn:
            conn.execute("DELETE FROM records")

    def export_csv(self, path):
        rows = self.list(limit=100000)
        fields = ["id", "ts", "mode", "source", "model", "total", "classes", "max_conf", "elapsed_ms", "snapshot"]
        with open(path, "w", newline="", encoding="utf-8-sig") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: row.get(k, "") for k in fields})
        return len(rows)

    def stats(self):
        with self._conn() as conn:
            total = conn.execute("SELECT COUNT(*) FROM records").fetchone()[0]
            alarms = conn.execute("SELECT COUNT(*) FROM records WHERE total>0").fetchone()[0]
        return {"total": total, "alarms": alarms}
