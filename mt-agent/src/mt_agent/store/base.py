"""Persistence for the tree (and later EW's novelty events). SQLite first; any other backend implements `Store`
and registers itself with `register_backend` (see `store/__init__.py`)."""
from __future__ import annotations

from abc import ABC, abstractmethod

from mt_agent.schemas.models import TreeNode, TreeRecord, Window


class Store(ABC):
    """What the tree needs from a database. A backend must pass `tests/test_store.py`, which runs the same checks on each one."""

    @abstractmethod
    def put_node(self, node: TreeNode) -> None:
        """Write a node and its child links (in `node.child_ids` order) in one step. Writing an id again replaces it.

        The children and, for a leaf, its window must be stored already: a backend with foreign keys raises on a dangling id."""

    @abstractmethod
    def get_node(self, node_id: str) -> TreeNode | None: ...

    @abstractmethod
    def children(self, node_id: str) -> list[TreeNode]:
        """The node's children in the order they were summarized in; empty for a leaf."""

    @abstractmethod
    def node_for_window(self, dataset: str, window_id: str, producer: str) -> TreeNode | None:
        """Cached leaf for a window, if this agent (`producer`) already evaluated it."""

    @abstractmethod
    def put_window(self, window: Window) -> None:
        """Keep the window's raw lines so a stored tree is self-contained: `open_node` on a leaf reads them from here."""

    @abstractmethod
    def get_window(self, dataset: str, window_id: str) -> Window | None: ...

    @abstractmethod
    def put_tree(self, tree: TreeRecord) -> None:
        """Record a built tree (its top node, which must be stored, and scope). Recording the same top node again replaces the row."""

    @abstractmethod
    def list_trees(self) -> list[TreeRecord]:
        """Recorded trees, newest first."""

    def close(self) -> None:
        """Release the connection, if the backend holds one."""
