"""A progress bar for long runs, and an append-only log file of what happened (no model output).

On a terminal the bar redraws in place on stderr. Anywhere else (a pipe, `nohup`, a CI log) it prints one line per 5% instead,
so the output stays readable. The log file always gets the milestone lines, whatever the stream is.
"""
from __future__ import annotations

import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import TextIO

BAR_WIDTH = 30
MILESTONE = 5  # percent
REDRAW_EVERY = 0.2  # seconds


def fmt_duration(seconds: float) -> str:
    seconds = int(max(0, seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    return f"{minutes}m{secs:02d}s" if minutes else f"{secs}s"


class Progress:
    """`progress(done, total)` is the callback for `summarize_scope`; `note(line)` writes to the log file only."""

    def __init__(self, stream: TextIO | None = None, log_file: str | Path | None = None, *, clock=time.monotonic) -> None:
        self.stream = stream if stream is not None else sys.stderr
        self.log_file = Path(log_file) if log_file else None
        self.clock = clock
        self.live = self.stream.isatty()
        self.started = clock()
        self._last_draw = 0.0
        self._bucket = -1
        self._drawn = False
        if self.log_file:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)

    def note(self, line: str) -> None:
        if self.log_file:
            stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
            with self.log_file.open("a") as fh:
                fh.write(f"{stamp}  {line}\n")

    def _status(self, done: int, total: int) -> str:
        elapsed = self.clock() - self.started
        eta = f", eta ~{fmt_duration(elapsed / done * (total - done))}" if done else ""
        return f"{done}/{total} calls, {fmt_duration(elapsed)} elapsed{eta}"

    def __call__(self, done: int, total: int) -> None:
        total = max(total, 1)
        pct = min(100, 100 * done // total)
        bucket = pct // MILESTONE
        if bucket != self._bucket:  # a milestone: always logged, and printed when there is no live bar
            self._bucket = bucket
            line = f"progress {pct}% ({self._status(done, total)})"
            self.note(line)
            if not self.live:
                print(line, file=self.stream, flush=True)
        if self.live:
            now = self.clock()
            if done >= total or now - self._last_draw >= REDRAW_EVERY:
                self._last_draw = now
                filled = BAR_WIDTH * pct // 100
                print(f"\r[{'#' * filled}{'-' * (BAR_WIDTH - filled)}] {pct:3d}%  {self._status(done, total)}\033[K",
                      end="", file=self.stream, flush=True)
                self._drawn = True

    def finish(self) -> None:
        """End the live bar's line, so the next print starts clean."""
        if self.live and self._drawn:
            print(file=self.stream, flush=True)
            self._drawn = False
