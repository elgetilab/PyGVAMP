"""Recording optional-output failures so they are visible, not just printed.

The pipeline distinguishes two kinds of failure (claude/TOOL_READINESS_PLAN.md, W1):

* **required result** — training, transition matrix, ITS, CK, state assignments,
  diagnostics.  These propagate and make the CLI exit non-zero.
* **optional output** — PyMOL images, the interactive report, diagnostic/attention
  PNGs, the report's cluster structures.  These may fail without invalidating the
  run, but must not vanish into a log nobody reads: each one is recorded here,
  written to ``pipeline_summary.json`` under ``"warnings"`` and repeated in the
  final summary printed at the end of the run.

A *sink* is a plain list of dicts.  Functions that can produce optional-output
failures take one (usually as ``args.run_warnings``); ``None`` means "print only".
"""

from typing import Iterable, List, Optional


def record_warning(sink: Optional[list], source: str, message) -> dict:
    """Print an optional-output failure and append it to ``sink``.

    Parameters
    ----------
    sink : list or None
        Where to collect the warning. ``None`` prints only.
    source : str
        Short identifier of the step that failed (e.g. ``"pymol_state_ensemble"``).
    message : str or Exception
        What went wrong. Exceptions are rendered as ``"TypeName: text"``.
    """
    if isinstance(message, BaseException):
        text = f"{type(message).__name__}: {message}"
    else:
        text = str(message)
    entry = {'source': source, 'message': text}
    print(f"WARNING [{source}]: {text}")
    if sink is not None:
        sink.append(entry)
    return entry


def format_warning_summary(warnings: Iterable[dict]) -> str:
    """Human-readable block listing every recorded warning (empty string if none)."""
    warnings = list(warnings or [])
    if not warnings:
        return ""
    lines = [f"{len(warnings)} optional output(s) failed (results are unaffected):"]
    for w in warnings:
        where = w.get('experiment')
        prefix = f"[{where}] " if where else ""
        lines.append(f"  - {prefix}{w.get('source')}: {w.get('message')}")
    return "\n".join(lines)


def tag_warnings(warnings: Iterable[dict], experiment: str) -> List[dict]:
    """Copy ``warnings`` with an ``experiment`` field added to each entry."""
    return [{**w, 'experiment': experiment} for w in (warnings or [])]


class RequiredResultError(RuntimeError):
    """A required result (see module docstring) could not be produced."""
