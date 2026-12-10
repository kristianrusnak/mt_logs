import sqlite3
import threading

import pytest

from mt_agent.config import load_config
from mt_agent.schemas.models import NoveltyReport, TreeNode, TreeRecord, Verdict, Window
from mt_agent.store import _BACKENDS, SqliteStore, Store, open_store, register_backend
from mt_agent.store.sqlite import sqlite_path


def make_store(kind, tmp_path):
    if kind == "memory":
        return SqliteStore("sqlite://")
    return SqliteStore(f"sqlite:///{tmp_path / 'sub' / 'trees.db'}")


@pytest.fixture(params=["memory", "file"])  # a new backend adds its factory here and has to pass every test below
def store(request, tmp_path):
    s = make_store(request.param, tmp_path)
    yield s
    s.close()


def node(node_id, level=0, window_id=None, child_ids=(), classification="normal", **kw):
    return TreeNode(
        id=node_id, level=level, verdict=Verdict(classification=classification, explanation=f"explanation of {node_id}"),
        dataset="bgl", producer="agent-v1.2@m", window_id=window_id, child_ids=list(child_ids), **kw,
    )


def put(store, n):
    """Store a node the way the orchestrator does: a leaf's window first."""
    if n.window_id and store.get_window(n.dataset, n.window_id) is None:
        store.put_window(Window(id=n.window_id, dataset=n.dataset, raw_lines=["line"]))
    store.put_node(n)


def test_node_round_trip(store):
    put(store, node("a", window_id="wa"))
    put(store, node("b", window_id="wb"))
    n = node("p", 1, child_ids=["a", "b"], classification="abnormal", start_ts="t1", end_ts="t2", normal_count=3, abnormal_count=2)
    put(store, n)
    assert store.get_node("p") == n
    assert store.get_node("missing") is None


def test_children_come_back_in_summarized_order(store):
    for i in ("c", "a", "b"):
        put(store, node(i, window_id=f"w-{i}"))
    put(store, node("p", 1, child_ids=["c", "a", "b"]))
    assert [c.id for c in store.children("p")] == ["c", "a", "b"]
    assert store.children("a") == []


def test_put_node_replaces_the_old_row_and_links(store):
    for i in ("a", "b", "c"):
        put(store, node(i, window_id=i))
    put(store, node("p", 1, child_ids=["a", "b"]))
    put(store, node("p", 1, child_ids=["c"], classification="abnormal"))
    assert [c.id for c in store.children("p")] == ["c"]
    assert store.get_node("p").verdict.classification == "abnormal"


def test_leaf_lookup_is_per_dataset_window_and_producer(store):
    put(store, node("leaf", window_id="w1"))
    assert store.node_for_window("bgl", "w1", "agent-v1.2@m").id == "leaf"
    assert store.node_for_window("bgl", "w1", "agent-v1.1@m") is None  # another agent version
    assert store.node_for_window("hdfs", "w1", "agent-v1.2@m") is None  # another dataset
    assert store.node_for_window("bgl", "w2", "agent-v1.2@m") is None


def test_parents_are_not_found_as_leaves(store):
    put(store, node("a", window_id="a"))
    put(store, node("p", 1, window_id=None, child_ids=["a"]))
    assert store.node_for_window("bgl", "p", "agent-v1.2@m") is None


def test_window_round_trip(store):
    w = Window(id="w1", dataset="bgl", raw_lines=["a", "b"], templates=["t"], start_ts="s", end_ts="e")
    store.put_window(w)
    assert store.get_window("bgl", "w1") == w
    assert store.get_window("hdfs", "w1") is None


def test_trees_newest_first_and_replaced_by_root(store):
    old = TreeRecord(root_id="r1", dataset="bgl", scope="last=10", fan_in=5, n_windows=10, created_at="2026-01-01T00:00:00+00:00")
    new = TreeRecord(root_id="r2", dataset="bgl", scope="last=20", fan_in=5, n_windows=20, created_at="2026-02-01T00:00:00+00:00")
    put(store, node("r1", window_id="w1"))
    put(store, node("r2", window_id="w2"))
    store.put_tree(old)
    store.put_tree(new)
    assert [t.root_id for t in store.list_trees()] == ["r2", "r1"]
    store.put_tree(old.model_copy(update={"scope": "first=10"}))
    assert [t.scope for t in store.list_trees()] == ["last=20", "first=10"]


def test_threads_can_share_one_store(store):
    def write(i):
        put(store, node(f"n{i}", window_id=f"w{i}"))

    threads = [threading.Thread(target=write, args=(i,)) for i in range(20)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert all(store.get_node(f"n{i}") for i in range(20))


def test_file_store_keeps_data_between_connections(tmp_path):
    first = make_store("file", tmp_path)
    put(first, node("a", window_id="w"))
    first.close()
    second = make_store("file", tmp_path)
    assert second.get_node("a").window_id == "w"
    second.close()


def test_schema_is_created_on_disk(tmp_path):
    make_store("file", tmp_path).close()
    db = sqlite3.connect(tmp_path / "sub" / "trees.db")
    names = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'")}
    cols = [r[1] for r in db.execute("PRAGMA table_info(nodes)")]
    db.close()
    assert {"nodes", "node_children", "windows", "trees", "nodes_by_window"} <= names
    assert cols == ["id", "dataset", "level", "window_id", "producer", "classification", "explanation", "start_ts", "end_ts",
                    "normal_count", "abnormal_count", "novel_count"]


def test_optional_fields_and_text_survive_a_round_trip(store):
    with_novel = node("a", window_id="w", novel_count=4)
    put(store, with_novel)
    put(store, node("b", window_id="w2"))
    assert store.get_node("a").novel_count == 4
    b = store.get_node("b")
    assert (b.novel_count, b.start_ts, b.end_ts, b.child_ids) == (None, None, None, [])
    tricky = TreeNode(id="t", level=0, window_id="wt", verdict=Verdict(classification="abnormal", explanation="ü 日本語\nline 2 'q' \"dq\"; DROP TABLE nodes;--"))
    put(store, tricky)
    assert store.get_node("t") == tricky
    assert store.get_node("a") == with_novel  # the table survived


def test_put_node_without_children_drops_the_old_links(store):
    put(store, node("a", window_id="a"))
    put(store, node("p", 1, child_ids=["a"]))
    put(store, node("p", 1, child_ids=[]))
    assert store.children("p") == []
    assert store.get_node("p").child_ids == []


def test_one_child_can_belong_to_several_parents(store):
    put(store, node("a", window_id="a"))
    put(store, node("p1", 1, child_ids=["a"]))
    put(store, node("p2", 1, child_ids=["a"]))
    assert [c.id for c in store.children("p1")] == [c.id for c in store.children("p2")] == ["a"]


def test_two_agent_versions_cache_the_same_window_separately(store):
    put(store, node("old", window_id="w").model_copy(update={"producer": "agent-v1.1@m"}))
    put(store, node("new", window_id="w"))
    assert store.node_for_window("bgl", "w", "agent-v1.1@m").id == "old"
    assert store.node_for_window("bgl", "w", "agent-v1.2@m").id == "new"


def test_window_is_replaced_and_keeps_novelty(store):
    store.put_window(Window(id="w", dataset="bgl", raw_lines=["a"]))
    w2 = Window(id="w", dataset="bgl", raw_lines=["b", "c"], novelty=NoveltyReport(novel_templates=["t"]), detector_hint=0.5)
    store.put_window(w2)
    assert store.get_window("bgl", "w") == w2


def test_a_failed_put_node_leaves_the_old_node_and_links(store):
    put(store, node("a", window_id="a"))
    put(store, node("p", 1, child_ids=["a"], classification="normal"))
    broken = node("p", 1, classification="abnormal").model_copy(update={"child_ids": [None]})  # copy skips validation; NOT NULL fails
    with pytest.raises(sqlite3.IntegrityError):
        store.put_node(broken)
    assert store.get_node("p").verdict.classification == "normal"
    assert [c.id for c in store.children("p")] == ["a"]


def test_windows_and_trees_persist_between_connections(tmp_path):
    first = make_store("file", tmp_path)
    first.put_window(Window(id="w", dataset="bgl", raw_lines=["a"]))
    put(first, node("r", window_id="w"))
    first.put_tree(TreeRecord(root_id="r", dataset="bgl", scope="last=1", fan_in=5, n_windows=1, created_at="2026-01-01T00:00:00+00:00"))
    first.close()
    second = make_store("file", tmp_path)
    assert second.get_window("bgl", "w").raw_lines == ["a"]
    assert [t.root_id for t in second.list_trees()] == ["r"]
    second.close()


def test_empty_store_answers_with_nothing(store):
    assert store.get_node("x") is None
    assert store.children("x") == []
    assert store.node_for_window("bgl", "w", "p") is None
    assert store.get_window("bgl", "w") is None
    assert store.list_trees() == []


# --- foreign keys


def test_a_leaf_needs_its_window_first(store):
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        store.put_node(node("leaf", window_id="w1"))
    assert store.get_node("leaf") is None
    # the window belongs to a dataset: the same id in another dataset does not count
    store.put_window(Window(id="w1", dataset="hdfs", raw_lines=["a"]))
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        store.put_node(node("leaf", window_id="w1"))


def test_a_parent_needs_its_children_first_and_nothing_is_written_without_them(store):
    put(store, node("a", window_id="a"))
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        store.put_node(node("p", 1, child_ids=["a", "ghost"]))
    assert store.get_node("p") is None  # the node row went back with its links
    assert store.children("p") == []


def test_a_node_cannot_be_its_own_child(store):
    put(store, node("a", window_id="a"))
    with pytest.raises(sqlite3.IntegrityError):
        store.put_node(node("a", 1, child_ids=["a"]))
    assert store.get_node("a").level == 0


def test_a_tree_needs_its_root_node(store):
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        store.put_tree(TreeRecord(root_id="ghost", dataset="bgl", scope="last=1", fan_in=5, n_windows=1, created_at="2026-01-01T00:00:00+00:00"))
    assert store.list_trees() == []


def test_replacing_a_node_or_window_that_is_referenced_keeps_the_references(store):
    put(store, node("a", window_id="w"))
    put(store, node("p", 1, child_ids=["a"]))
    store.put_tree(TreeRecord(root_id="p", dataset="bgl", scope="last=1", fan_in=5, n_windows=1, created_at="2026-01-01T00:00:00+00:00"))
    store.put_node(node("a", window_id="w", classification="abnormal"))  # re-judged leaf
    store.put_node(node("p", 1, child_ids=["a"], classification="abnormal"))
    store.put_window(Window(id="w", dataset="bgl", raw_lines=["changed"]))
    assert [c.verdict.classification for c in store.children("p")] == ["abnormal"]
    assert store.get_window("bgl", "w").raw_lines == ["changed"]
    assert [t.root_id for t in store.list_trees()] == ["p"]


def test_every_connection_enforces_foreign_keys(tmp_path):
    make_store("file", tmp_path).close()
    again = make_store("file", tmp_path)  # a reopened file must enforce them too
    with pytest.raises(sqlite3.IntegrityError):
        again.put_node(node("leaf", window_id="nope"))
    again.close()


def test_declared_foreign_keys(tmp_path):
    make_store("file", tmp_path).close()
    db = sqlite3.connect(tmp_path / "sub" / "trees.db")
    fks = {(t, r[2], r[3], r[4]) for t in ("nodes", "node_children", "trees")
           for r in db.execute(f"PRAGMA foreign_key_list({t})")}
    db.close()
    assert fks == {
        ("nodes", "windows", "dataset", "dataset"), ("nodes", "windows", "window_id", "id"),
        ("node_children", "nodes", "parent_id", "id"), ("node_children", "nodes", "child_id", "id"),
        ("trees", "nodes", "root_id", "id"),
    }


def test_a_database_from_before_foreign_keys_is_refused_with_a_clear_message(tmp_path):
    path = tmp_path / "old.db"
    db = sqlite3.connect(path)
    db.executescript("CREATE TABLE node_children (parent_id TEXT NOT NULL, position INTEGER NOT NULL, child_id TEXT NOT NULL);")
    db.close()
    with pytest.raises(RuntimeError, match="foreign keys"):
        SqliteStore(f"sqlite:///{path}")


@pytest.mark.parametrize("url,path", [
    ("sqlite:///mt_agent.db", "mt_agent.db"),
    ("sqlite:////abs/x.db", "/abs/x.db"),
    ("sqlite://", ":memory:"),
    ("sqlite:///:memory:", ":memory:"),
])
def test_sqlite_path(url, path):
    assert sqlite_path(url) == path


def test_open_store_picks_the_backend_by_scheme():
    assert isinstance(open_store("sqlite://"), SqliteStore)
    with pytest.raises(ValueError, match="no store backend"):
        open_store("postgresql://host/db")

    class Fake(Store):
        def __init__(self, url):
            self.url = url

        put_node = get_node = children = node_for_window = put_window = get_window = put_tree = list_trees = lambda *a, **k: None

    register_backend("fake", Fake)
    try:
        assert open_store("fake://x").url == "fake://x"
    finally:
        _BACKENDS.pop("fake")


def test_default_config_store_opens_a_sqlite_database():
    assert load_config().store.url.startswith("sqlite:")
