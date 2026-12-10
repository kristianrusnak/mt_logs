"""Tool: how common are this window's log templates in normal and in abnormal reference logs."""
from mt_agent.reference import ReferenceIndex, profile_window
from mt_agent.schemas.models import Window
from mt_agent.tools.registry import register


@register("template_stats")
def template_stats(window: Window, index: ReferenceIndex, lines: list[int] | None = None) -> dict:
    """Reference counts for the templates of the window being judged.

    `window` and `index` are bound by the agent loop; only `lines` is the model's argument: 1-based line numbers
    to look up, or omitted for every distinct template in the window.

    Per template: the lines it occupies, how often it occurs in the window, and for each label (normal, abnormal)
    its number of lines and windows in the reference pool, those as shares of the label's total (`line_rate`,
    `window_rate`), and `windows_with_count_ge`, the share of that label's windows containing the template that have
    at least this many occurrences. A template the pool never saw is reported with `seen_in_reference: false`.
    """
    return profile_window(index, window, lines)
