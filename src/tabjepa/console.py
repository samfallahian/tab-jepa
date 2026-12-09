"""Console output for the command-line tools.

Two audiences read this output, and they want different things:

* **A person at a terminal** wants to see that the run is alive, how far along it
  is, and whether it is getting better -- without scrolling through forty metrics
  per epoch. On a TTY this module draws a live progress bar, prints one aligned
  table row per epoch with the best epoch highlighted, and uses colour.
* **A log file** (``run_benchmarks.sh`` redirects to ``logs/<dataset>.log``) must
  stay plain text that greps and diffs cleanly. Off a TTY there is no colour, no
  carriage-return redrawing, and progress is reported as an occasional plain line
  only when a unit of work is slow enough to need it.

Nothing here depends on torch or on a third-party package. Every write goes
through ``sys.stdout`` looked up *at call time*, so pytest's ``capsys`` and any
caller that swaps the stream see the output.

Environment overrides: ``NO_COLOR`` disables colour, ``FORCE_COLOR`` enables it
off a TTY, and ``TABJEPA_PLAIN=1`` forces the log-file rendering on a terminal.
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import math
import os
import shutil
import sys
import textwrap
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

_STATE: dict[str, Any] = {"verbose": False, "metrics": None}


def configure(*, verbose: bool | None = None) -> None:
    """Set process-wide output options (called once by each CLI)."""

    if verbose is not None:
        _STATE["verbose"] = bool(verbose)


def verbose() -> bool:
    return bool(_STATE["verbose"])


def _stream() -> TextIO:
    return sys.stdout


def interactive() -> bool:
    """True when output is a real terminal that can redraw a line in place."""

    if os.environ.get("TABJEPA_PLAIN", "") not in ("", "0"):
        return False
    stream = _stream()
    try:
        tty = stream.isatty()
    except (AttributeError, ValueError):
        return False
    return bool(tty) and os.environ.get("TERM", "") != "dumb"


def _color() -> bool:
    if "NO_COLOR" in os.environ:
        return False
    if os.environ.get("FORCE_COLOR", "") not in ("", "0"):
        return True
    return interactive()


def _unicode() -> bool:
    encoding = getattr(_stream(), "encoding", None) or "ascii"
    try:
        "━╸·★✓↳█".encode(encoding)
    except (LookupError, UnicodeEncodeError):
        return False
    return True


def _glyphs() -> dict[str, str]:
    if _unicode():
        return {"rule": "━", "thin": "─", "dot": "·", "best": "★", "ok": "✓",
                "warn": "!", "event": "↳", "fill": "━", "empty": "━", "head": "╸",
                "dash": "—", "sep": "│", "arrow": "←", "ellipsis": "…"}
    return {"rule": "=", "thin": "-", "dot": "|", "best": "*", "ok": "ok", "warn": "!",
            "event": "->", "fill": "#", "empty": "-", "head": ">", "dash": "-", "sep": "|",
            "arrow": "<-", "ellipsis": "..."}


def glyph(name: str) -> str:
    """A display glyph (``dot``, ``best``, ``arrow``...) with an ASCII fallback."""

    return _glyphs()[name]


def width() -> int:
    """Usable line width: the terminal's on a TTY, a fixed 100 in log files."""

    if not interactive():
        return 100
    return max(60, min(160, shutil.get_terminal_size((100, 24)).columns))


_CODES = {"bold": "1", "dim": "2", "italic": "3", "red": "31", "green": "32",
          "yellow": "33", "blue": "34", "magenta": "35", "cyan": "36", "gray": "90"}


def paint(text: str, *styles: str) -> str:
    """Wrap ``text`` in ANSI styles when colour is on; return it unchanged otherwise."""

    codes = [_CODES[name] for name in styles if name in _CODES]
    if not codes or not _color():
        return text
    return f"\033[{';'.join(codes)}m{text}\033[0m"


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def duration(seconds: float) -> str:
    """``42.1s``, ``3m07s``, ``1h04m`` -- compact and fixed-ish width."""

    if not math.isfinite(seconds) or seconds < 0:
        return "?"
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, secs = divmod(round(seconds), 60)
    if minutes < 60:
        return f"{minutes}m{secs:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m"


def number(value: object, kind: str = "num") -> str:
    """Format one metric cell. ``kind`` is ``num``, ``pct``, ``lr`` or ``int``."""

    if value is None:
        return _glyphs()["dash"]
    if isinstance(value, str):
        return value
    try:
        value = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    if kind == "pct":
        return f"{100.0 * value:.1f}%"
    if kind == "lr":
        return f"{value:.1e}"
    if kind == "int":
        return f"{round(value):,}"
    if kind == "f1":
        return f"{value:,.1f}"
    magnitude = abs(value)
    if magnitude == 0:
        return "0"
    if magnitude >= 1e5 or magnitude < 1e-4:
        return f"{value:.2e}"
    if magnitude >= 1000:
        return f"{value:,.0f}"
    if magnitude >= 100:
        return f"{value:.2f}"
    return f"{value:.4f}"


def mapping(values: Mapping[str, object]) -> str:
    """``{'a': 1, 'b': 2}`` as ``a 1, b 2``; ``none`` when empty."""

    if not values:
        return "none"
    return ", ".join(f"{key} {value}" for key, value in values.items())


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    ellipsis = _glyphs()["ellipsis"]
    return text[: max(0, limit - len(ellipsis))] + ellipsis


# ---------------------------------------------------------------------------
# Writing (coordinated with a live progress bar)
# ---------------------------------------------------------------------------

_ACTIVE_BAR: list[Progress] = []


def _write(line: str = "") -> None:
    """Print one line, clearing and then redrawing any live progress bar around it."""

    stream = _stream()
    bar = _ACTIVE_BAR[-1] if _ACTIVE_BAR else None
    if bar is not None and bar.drawn:
        stream.write("\r\033[2K")
    stream.write(line + "\n")
    if bar is not None and bar.drawn:
        bar.redraw()
    stream.flush()


def blank() -> None:
    _write("")


def line(text: str = "") -> None:
    """Print a raw line (already formatted)."""

    _write(text)


def header(title: str, subtitle: str = "") -> None:
    """A heavy full-width rule naming a run or a stage."""

    glyph = _glyphs()
    plain = f"{glyph['rule'] * 2} {title}" + (f"  {subtitle}" if subtitle else "") + " "
    fill = max(3, width() - len(plain))
    text = (
        paint(f"{glyph['rule'] * 2} ", "cyan")
        + paint(title, "bold", "cyan")
        + (paint(f"  {subtitle}", "dim") if subtitle else "")
        + " "
        + paint(glyph["rule"] * fill, "cyan")
    )
    _write("")
    _write(text)


def subheader(title: str) -> None:
    glyph = _glyphs()
    plain = f"{glyph['thin'] * 2} {title} "
    fill = max(3, min(width(), 72) - len(plain))
    _write(paint(f"{glyph['thin'] * 2} ", "dim") + paint(title, "bold")
           + " " + paint(glyph["thin"] * fill, "dim"))


def fields(items: Iterable[tuple[str, object]] | Mapping[str, object], indent: int = 2) -> None:
    """Aligned ``key   value`` lines. ``None`` values are skipped."""

    pairs = list(items.items() if isinstance(items, Mapping) else items)
    pairs = [(str(key), value) for key, value in pairs if value is not None]
    if not pairs:
        return
    key_width = max(len(key) for key, _ in pairs)
    pad = " " * indent
    for key, value in pairs:
        _write(f"{pad}{paint(key.ljust(key_width), 'dim')}  {value}")


def _wrapped(indent: int, marker: str, message: str, *styles: str,
             marker_styles: tuple[str, ...] = ()) -> None:
    """Write ``marker message`` wrapped to the line width, continuation lines aligned."""

    lead = " " * indent
    hang = " " * (indent + len(marker) + 1)
    lines = textwrap.wrap(message, max(30, width() - len(hang)),
                          break_on_hyphens=False, break_long_words=False) or [""]
    marker_text = paint(marker, *(marker_styles or styles))
    _write(f"{lead}{marker_text} {paint(lines[0], *styles)}")
    for rest in lines[1:]:
        _write(f"{hang}{paint(rest, *styles)}")


def info(message: str) -> None:
    _write(f"  {message}")


def note(message: str) -> None:
    _wrapped(2, _glyphs()["dot"], message, "dim")


def event(message: str) -> None:
    """An in-stage occurrence (anneal start, early stop) shown under the epoch rows."""

    _wrapped(4, _glyphs()["event"], message, "yellow")


def success(message: str) -> None:
    _wrapped(2, _glyphs()["ok"], message, marker_styles=("green", "bold"))


def warning(message: str) -> None:
    _wrapped(2, "warning:", message, "yellow", marker_styles=("yellow", "bold"))


def metric_block(
    groups: Sequence[tuple[str, Mapping[str, object]]], indent: int = 4,
) -> None:
    """Every metric of a few named groups, wrapped into aligned cells.

    Used for ``--verbose`` epoch detail and for the final validation summary. Names
    are kept exactly as they appear in ``metrics.jsonl`` so the two can be matched.
    """

    groups = [(label, values) for label, values in groups if values]
    if not groups:
        return
    label_width = max(len(label) for label, _ in groups)
    cells_by_group = [
        (label, [f"{name} {number(value)}" for name, value in values.items()])
        for label, values in groups
    ]
    cell_width = max(len(cell) for _, cells in cells_by_group for cell in cells) + 2
    usable = max(cell_width, width() - indent - label_width - 2)
    per_line = max(1, usable // cell_width)
    pad = " " * indent
    for label, cells in cells_by_group:
        for start in range(0, len(cells), per_line):
            chunk = "".join(cell.ljust(cell_width) for cell in cells[start:start + per_line])
            prefix = label.ljust(label_width) if start == 0 else " " * label_width
            _write(f"{pad}{paint(prefix, 'cyan')}  {paint(chunk.rstrip(), 'dim')}")


# ---------------------------------------------------------------------------
# Progress bar
# ---------------------------------------------------------------------------


class Progress:
    """A single-line progress bar on a TTY; periodic plain lines in a log file.

    ``plain_every`` is the minimum number of seconds between plain-mode lines; with
    ``None`` nothing is printed off a TTY, which is right for a unit of work whose
    completion is reported anyway (a training epoch prints its own table row).
    """

    def __init__(
        self,
        total: int,
        label: str,
        *,
        unit: str = "it",
        plain_every: float | None = None,
        enabled: bool = True,
    ):
        self.total = max(0, int(total))
        self.label = label
        self.unit = unit
        self.plain_every = plain_every
        self.enabled = enabled
        self.completed = 0
        self.status = ""
        self.postfix: dict[str, object] = {}
        self.started = time.monotonic()
        self.drawn = False
        self._interactive = False
        self._last_draw = 0.0
        self._last_plain: float | None = None

    # context management -------------------------------------------------
    def __enter__(self) -> Progress:  # noqa: PYI034 (typing.Self needs 3.11)
        self.started = time.monotonic()
        self._interactive = self.enabled and interactive()
        if self.enabled:
            _ACTIVE_BAR.append(self)
        self.redraw(force=True)
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self in _ACTIVE_BAR:
            _ACTIVE_BAR.remove(self)
        if self.drawn:
            _stream().write("\r\033[2K")
            _stream().flush()
            self.drawn = False

    # updates ------------------------------------------------------------
    def advance(self, amount: int = 1, **postfix: object) -> None:
        self.completed += amount
        if postfix:
            self.postfix.update(postfix)
        self.redraw()

    def update(self, *, completed: int | None = None, total: int | None = None,
               label: str | None = None, status: str | None = None,
               **postfix: object) -> None:
        if completed is not None:
            self.completed = completed
        if total is not None:
            self.total = max(0, int(total))
        if label is not None:
            self.label = label
        if status is not None:
            self.status = status
        if postfix:
            self.postfix.update(postfix)
        # A status change is rare and informative (``validating``, ``repairing``):
        # always show it, never throttle it away.
        self.redraw(force=status is not None or label is not None)

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self.started

    def _rate_eta(self) -> tuple[float, float]:
        elapsed = max(self.elapsed, 1e-9)
        rate = self.completed / elapsed
        remaining = max(0, self.total - self.completed)
        eta = remaining / rate if rate > 0 else math.inf
        return rate, eta

    def _postfix_text(self) -> str:
        return "  ".join(f"{key} {number(value)}" for key, value in self.postfix.items())

    # rendering ----------------------------------------------------------
    def redraw(self, force: bool = False) -> None:
        if not self.enabled:
            return
        now = time.monotonic()
        if self._interactive:
            if not force and now - self._last_draw < 0.1 and self.completed < self.total:
                return
            self._last_draw = now
            stream = _stream()
            stream.write("\r\033[2K" + self._render_tty())
            stream.flush()
            self.drawn = True
            return
        if self.plain_every is None:
            return
        if self._last_plain is None:
            self._last_plain = now
            return
        # A status change (``validating``, ``repairing``) is worth a line only once the
        # work is already slow; otherwise every short epoch would log one.
        slow_status = force and bool(self.status) and self.elapsed >= self.plain_every
        if now - self._last_plain >= self.plain_every or slow_status:
            self._last_plain = now
            rate, eta = self._rate_eta()
            pct = 100.0 * self.completed / self.total if self.total else 100.0
            parts = [f"  {self.label}", f"{self.completed:,}/{self.total:,} {self.unit}",
                     f"({pct:.0f}%)", f"{rate:.1f} {self.unit}/s",
                     f"elapsed {duration(self.elapsed)}"]
            if math.isfinite(eta) and self.completed < self.total:
                parts.append(f"eta {duration(eta)}")
            if self.status:
                parts.append(f"[{self.status}]")
            postfix = self._postfix_text()
            if postfix:
                parts.append(postfix)
            _stream().write(" ".join(parts) + "\n")
            _stream().flush()

    def _render_tty(self) -> str:
        glyph = _glyphs()
        total = max(1, self.total)
        fraction = min(1.0, self.completed / total)
        bar_width = 24
        filled = int(fraction * bar_width)
        head = glyph["head"] if 0 < filled < bar_width else ""
        empty = bar_width - filled - len(head)
        bar = (paint(glyph["fill"] * filled + head, "magenta")
               + paint(glyph["empty"] * max(0, empty), "gray"))
        rate, eta = self._rate_eta()
        counts = f"{self.completed:,}/{self.total:,} {self.unit}"
        timing = f"{duration(self.elapsed)}"
        if self.completed < self.total and math.isfinite(eta):
            timing += f" < {duration(eta)}"
        speed = f"{rate:.1f} {self.unit}/s" if rate >= 1 or rate == 0 else f"{1 / rate:.1f}s/{self.unit}"
        tail = self.status or self._postfix_text()
        plain = f"  {self.label}  {'x' * bar_width}  {counts}  {speed}  {timing}  "
        room = width() - 1 - len(plain)
        tail = _truncate(tail, room) if room > 4 else ""
        return (f"  {paint(self.label, 'bold')}  {bar}  {counts}  "
                f"{paint(speed, 'dim')}  {paint(timing, 'cyan')}  "
                + (paint(tail, "yellow") if self.status else paint(tail, "dim")))


# ---------------------------------------------------------------------------
# Hook for per-step progress deep inside the sampler
# ---------------------------------------------------------------------------

_STEP_HOOK: contextvars.ContextVar[Callable[[Any], None] | None] = contextvars.ContextVar(
    "tabjepa_step_hook", default=None
)


def step_hook() -> Callable[[Any], None] | None:
    """The callback the flow integrator should call after each step, if any.

    A context variable rather than a parameter: the integrator sits four calls below
    ``synthesize`` (``sample_conditional`` -> ``_sample_once`` -> ``flow.sample``), and
    threading a callback through every signature would change the model API for the
    sake of a progress bar. Outside :func:`steps_reporting_to` this returns ``None`` and
    the integrator does no extra work -- training-time validation sampling stays silent.
    """

    return _STEP_HOOK.get()


@contextlib.contextmanager
def steps_reporting_to(callback: Callable[[Any], None]) -> Iterator[None]:
    token = _STEP_HOOK.set(callback)
    try:
        yield
    finally:
        _STEP_HOOK.reset(token)


# ---------------------------------------------------------------------------
# Epoch table
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Column:
    """One table column. ``priority`` 0 is always shown; higher drops first when narrow."""

    label: str
    kind: str = "num"
    width: int = 8
    priority: int = 0


class EpochTable:
    """One aligned row per epoch, with the best epoch starred.

    The header is reprinted every ``repeat`` rows on a terminal so it is never far
    above the row being read; in a log file it is printed once per stage.
    """

    FIXED = (Column("epoch", "str", 8), Column("time", "str", 7), Column("lr", "lr", 7))
    TAIL = (Column("score", "num", 9), Column("best", "str", 7))

    def __init__(self, columns: Sequence[Column], epochs: int, repeat: int = 30):
        self.epochs = epochs
        self.repeat = repeat
        self._rows = 0
        budget = width() - 2
        chosen = list(columns)
        fixed = sum(c.width + 1 for c in self.FIXED + self.TAIL) + 2

        def used() -> int:
            return fixed + sum(c.width + 1 for c in chosen)

        # Narrow terminal: drop the least important stage columns first. Log files
        # use a fixed width of 100, so their layout does not depend on the window.
        while used() > budget and any(c.priority > 0 for c in chosen):
            worst = max(c.priority for c in chosen)
            for index in range(len(chosen) - 1, -1, -1):
                if chosen[index].priority == worst:
                    del chosen[index]
                    break
        self.columns = tuple(chosen)

    def _header(self) -> None:
        glyph = _glyphs()
        cells = [c.label.rjust(c.width) for c in self.FIXED]
        stage = [c.label.rjust(c.width) for c in self.columns]
        tail = [c.label.rjust(c.width) if c.label != "best" else c.label.ljust(c.width)
                for c in self.TAIL]
        text = " ".join(cells) + f" {glyph['sep']} " + " ".join(stage) + f" {glyph['sep']} " + " ".join(tail)
        _write(paint("  " + text.rstrip(), "bold"))
        _write(paint("  " + glyph["thin"] * len(text.rstrip()), "dim"))

    def row(
        self,
        epoch: int,
        seconds: float | None,
        lr: float | None,
        cells: Mapping[str, object],
        score: float | None,
        best_epoch: int,
        improved: bool,
        marker: str = "",
    ) -> None:
        if self._rows == 0 or (interactive() and self._rows % self.repeat == 0):
            self._header()
        self._rows += 1
        glyph = _glyphs()
        epoch_text = f"{epoch}/{self.epochs}".rjust(self.FIXED[0].width)
        time_text = (duration(seconds) if seconds is not None else glyph["dash"]).rjust(
            self.FIXED[1].width)
        lr_text = number(lr, "lr").rjust(self.FIXED[2].width)
        stage = []
        for column in self.columns:
            value = cells.get(column.label)
            stage.append(number(value, column.kind).rjust(column.width))
        score_text = number(score).rjust(self.TAIL[0].width)
        # The last column is not padded, so rows carry no trailing whitespace.
        if improved:
            best_cell = paint(f"{glyph['best']} {marker}".strip(), "green", "bold")
            score_cell = paint(score_text, "green", "bold")
        else:
            best_cell = paint(f"({best_epoch})", "dim")
            score_cell = score_text
        text = (
            "  " + paint(epoch_text, "bold") + " " + paint(time_text, "dim") + " "
            + paint(lr_text, "dim") + f" {paint(glyph['sep'], 'dim')} " + " ".join(stage)
            + f" {paint(glyph['sep'], 'dim')} " + score_cell + " " + best_cell
        )
        _write(text.rstrip())


# ---------------------------------------------------------------------------
# metrics.jsonl
# ---------------------------------------------------------------------------


def open_metrics_log(path: str | Path) -> Path:
    """Start appending one JSON object per record to ``path`` (truncated first)."""

    close_metrics_log()
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    _STATE["metrics"] = destination.open("w", encoding="utf-8")
    return destination


def close_metrics_log() -> None:
    handle = _STATE.get("metrics")
    if handle is not None:
        handle.close()
    _STATE["metrics"] = None


def record(**payload: object) -> None:
    """Append one record to the open metrics log; a no-op when none is open."""

    handle = _STATE.get("metrics")
    if handle is None:
        return
    payload = {"time": round(time.time(), 3), **payload}
    handle.write(json.dumps(payload, default=_json_default, allow_nan=True) + "\n")
    handle.flush()


def _json_default(value: object) -> object:
    try:
        return float(value)  # numpy / torch scalars
    except (TypeError, ValueError):
        return str(value)
