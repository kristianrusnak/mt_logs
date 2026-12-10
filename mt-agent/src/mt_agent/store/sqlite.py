"""SQLite backend: `windows`, `nodes`, `node_children` and `trees` tables, linked by foreign keys (enforced: every connection
turns `PRAGMA foreign_keys` on). A novelty-events table is added with EW."""
from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

from mt_agent.schemas.models import TreeNode, TreeRecord, Verdict, Window
from mt_agent.store import register_backend
from mt_agent.store.base import Store

SCHEMA = """
CREATE TABLE IF NOT EXISTS windows (
    dataset TEXT NOT NULL,
    id TEXT NOT NULL,
    body TEXT NOT NULL,
    PRIMARY KEY (dataset, id)
);
CREATE TABLE IF NOT EXISTS nodes (
    id TEXT PRIMARY KEY,
    dataset TEXT NOT NULL,
    level INTEGER NOT NULL,
    window_id TEXT,
    producer TEXT NOT NULL,
    classification TEXT NOT NULL,
    explanation TEXT NOT NULL,
    start_ts TEXT,
    end_ts TEXT,
    normal_count INTEGER NOT NULL,
    abnormal_count INTEGER NOT NULL,
    novel_count INTEGER,
    FOREIGN KEY (dataset, window_id) REFERENCES windows (dataset, id)
);
CREATE INDEX IF NOT EXISTS nodes_by_window ON nodes (dataset, window_id, producer);
CREATE TABLE IF NOT EXISTS node_children (
    parent_id TEXT NOT NULL REFERENCES nodes (id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    child_id TEXT NOT NULL REFERENCES nodes (id),
    PRIMARY KEY (parent_id, position),
    CHECK (parent_id <> child_id)
);
CREATE INDEX IF NOT EXISTS node_children_by_child ON node_children (child_id);
CREATE TABLE IF NOT EXISTS trees (
    root_id TEXT PRIMARY KEY REFERENCES nodes (id),
    dataset TEXT NOT NULL,
    scope TEXT NOT NULL,
    fan_in INTEGER NOT NULL,
    n_windows INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
"""

NODE_COLUMNS = "id, dataset, level, window_id, producer, classification, explanation, start_ts, end_ts, normal_count, abnormal_count, novel_count"


UPSERT_NODE = (
    f"INSERT INTO nodes ({NODE_COLUMNS}) VALUES (?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT (id) DO UPDATE SET "
    + ", ".join(f"{c} = excluded.{c}" for c in NODE_COLUMNS.split(", ")[1:])
)  # not INSERT OR REPLACE: that deletes the row first, which the links and trees pointing at it would refuse


def sqlite_path(url: str) -> str:
    """`sqlite:///mt_agent.db` -> `mt_agent.db` (relative to the working directory), `sqlite:////abs/x.db` -> `/abs/x.db`,
    `sqlite://` and `sqlite:///:memory:` -> an in-memory database."""
    prefix = "sqlite://"
    if not url.startswith(prefix):
        raise ValueError(f"not a sqlite URL: {url!r}")
    path = url[len(prefix):]
    path = path[1:] if path.startswith("/") else path
    return path or ":memory:"


class SqliteStore(Store):
    def __init__(self, url: str) -> None:
        self.url = url
        path = sqlite_path(url)
        if path != ":memory:":
            Path(path).expanduser().parent.mkdir(parents=True, exist_ok=True)
        # One connection shared by the worker threads of a run, so every call holds the lock.
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.Lock()
        self._db.execute("PRAGMA foreign_keys = ON")  # off by default in SQLite, and per connection
        self._refuse_pre_foreign_key_file(path)
        with self._lock, self._db:
            self._db.executescript(SCHEMA)

    def _refuse_pre_foreign_key_file(self, path: str) -> None:
        """`CREATE TABLE IF NOT EXISTS` cannot add a foreign key to a table that is already there."""
        has_links = self._db.execute("SELECT 1 FROM sqlite_master WHERE name = 'node_children'").fetchone()
        if has_links and not self._db.execute("PRAGMA foreign_key_list(node_children)").fetchall():
            self._db.close()
            raise RuntimeError(f"{path} was created before the tables had foreign keys; delete it (it only caches model answers) or set another store.url")

    def put_node(self, node: TreeNode) -> None:
        row = (
            node.id, node.dataset, node.level, node.window_id, node.producer, node.verdict.classification,
            node.verdict.explanation, node.start_ts, node.end_ts, node.normal_count, node.abnormal_count, node.novel_count,
        )
        with self._lock, self._db:  # the `with` makes the node and its links one transaction
            self._db.execute(UPSERT_NODE, row)
            self._db.execute("DELETE FROM node_children WHERE parent_id = ?", (node.id,))
            self._db.executemany(
                "INSERT INTO node_children (parent_id, position, child_id) VALUES (?,?,?)",
                [(node.id, i, child) for i, child in enumerate(node.child_ids)],
            )

    def get_node(self, node_id: str) -> TreeNode | None:
        with self._lock:
            row = self._db.execute(f"SELECT {NODE_COLUMNS} FROM nodes WHERE id = ?", (node_id,)).fetchone()
            return self._node(row) if row else None

    def children(self, node_id: str) -> list[TreeNode]:
        with self._lock:
            rows = self._db.execute(
                f"SELECT {', '.join('n.' + c.strip() for c in NODE_COLUMNS.split(','))} FROM node_children c "
                "JOIN nodes n ON n.id = c.child_id WHERE c.parent_id = ? ORDER BY c.position",
                (node_id,),
            ).fetchall()
            return [self._node(r) for r in rows]

    def node_for_window(self, dataset: str, window_id: str, producer: str) -> TreeNode | None:
        with self._lock:
            row = self._db.execute(
                f"SELECT {NODE_COLUMNS} FROM nodes WHERE dataset = ? AND window_id = ? AND producer = ? AND level = 0",
                (dataset, window_id, producer),
            ).fetchone()
            return self._node(row) if row else None

    def put_window(self, window: Window) -> None:
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO windows (dataset, id, body) VALUES (?,?,?) ON CONFLICT (dataset, id) DO UPDATE SET body = excluded.body",
                (window.dataset, window.id, window.model_dump_json()),
            )

    def get_window(self, dataset: str, window_id: str) -> Window | None:
        with self._lock:
            row = self._db.execute("SELECT body FROM windows WHERE dataset = ? AND id = ?", (dataset, window_id)).fetchone()
        return Window.model_validate_json(row[0]) if row else None

    def put_tree(self, tree: TreeRecord) -> None:
        with self._lock, self._db:
            self._db.execute(
                "INSERT OR REPLACE INTO trees (root_id, dataset, scope, fan_in, n_windows, created_at) VALUES (?,?,?,?,?,?)",
                (tree.root_id, tree.dataset, tree.scope, tree.fan_in, tree.n_windows, tree.created_at),
            )

    def list_trees(self) -> list[TreeRecord]:
        with self._lock:
            rows = self._db.execute(
                "SELECT root_id, dataset, scope, fan_in, n_windows, created_at FROM trees ORDER BY created_at DESC, rowid DESC"
            ).fetchall()
        return [TreeRecord(root_id=r[0], dataset=r[1], scope=r[2], fan_in=r[3], n_windows=r[4], created_at=r[5]) for r in rows]

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def _node(self, row: tuple) -> TreeNode:
        (node_id, dataset, level, window_id, producer, classification, explanation, start_ts, end_ts, normal, abnormal, novel) = row
        child_ids = [r[0] for r in self._db.execute("SELECT child_id FROM node_children WHERE parent_id = ? ORDER BY position", (node_id,))]
        return TreeNode(
            id=node_id, level=level, verdict=Verdict(classification=classification, explanation=explanation),
            dataset=dataset, producer=producer, window_id=window_id, child_ids=child_ids, start_ts=start_ts, end_ts=end_ts,
            normal_count=normal, abnormal_count=abnormal, novel_count=novel,
        )


register_backend("sqlite", SqliteStore)
