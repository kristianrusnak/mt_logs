"""Reference index behind the `template_stats` tool: how often each log template occurs in known-normal and known-abnormal logs."""
from mt_agent.reference.index import ReferenceIndex, profile_window

__all__ = ["ReferenceIndex", "profile_window"]
