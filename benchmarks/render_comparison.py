"""Render a compare_arcticdb.py results file as a Markdown report (used for the PR comment).

Usage:
    python benchmarks/render_comparison.py results.json [--run-url URL] > report.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

MARKER = "<!-- qdb-perf-comparison -->"
NAMES = {"qdb": "QDB", "arcticdb": "ArcticDB", "duckdb": "DuckDB"}


def fmt(op: str, value: float | None) -> str:
    """Format a value as ms with adaptive precision, MB for disk sizes, n/a when missing."""
    if value is None:
        return "n/a"
    if "MB" in op:
        return f"{value:.1f}"
    ms = value * 1000
    return f"{ms:.0f}" if ms >= 100 else f"{ms:.1f}" if ms >= 10 else f"{ms:.2f}"


def render(data: dict, run_url: str | None) -> str:
    """Build the Markdown report from a results file's contents."""
    env = data["environment"]
    summary = data["summary"]
    engines = data.get("engines") or list(summary)
    if "qdb" not in engines:
        raise SystemExit("results must include qdb: the report compares every engine with it")
    others = [e for e in engines if e != "qdb"]
    ops = list(dict.fromkeys(op for e in engines for op in summary[e]))

    def label(engine: str) -> str:
        return f"{NAMES.get(engine, engine)} {env.get(engine) or ''}".strip()

    header = [
        "Operation",
        *(label(e) for e in engines),
        *(f"{NAMES.get(e, e)} ÷ QDB" for e in others),
    ]
    lines = [
        "| " + " | ".join(header) + " |",
        "|---|" + "---:|" * (len(header) - 1),
    ]
    wins = dict.fromkeys(others, 0)
    compared = dict.fromkeys(others, 0)
    for op in ops:
        values = {e: summary[e].get(op) for e in engines}
        present = {e: v for e, v in values.items() if v is not None}
        best = min(present, key=present.get) if len(present) > 1 else None
        cells = [op]
        for e in engines:
            text = fmt(op, values[e])
            cells.append(f"**{text}**" if e == best else text)
        q = values.get("qdb")
        for e in others:
            v = values[e]
            if q is None or v is None or q == 0:
                cells.append("n/a")
                continue
            ratio = v / q
            compared[e] += 1
            wins[e] += ratio >= 1
            mark = "🟢" if ratio >= 1.05 else "🔴" if ratio < 0.95 else "⚪"
            cells.append(f"{ratio:.2f}x {mark}")
        lines.append("| " + " | ".join(cells) + " |")

    source = data.get("source") or {}
    rev = (source.get("revision") or "unknown")[:12]
    rounds = len(next(iter(data["rounds"].values()), []))
    tally = ", ".join(
        f"QDB at least as fast as {NAMES.get(e, e)} in {wins[e]}/{compared[e]}" for e in others
    )
    out = [
        MARKER,
        "## Performance comparison: QDB vs " + " vs ".join(label(e) for e in others),
        "",
        f"QDB at `{rev}`. Times are milliseconds (lower is better; fastest in bold), disk in MB. "
        "**Ratio = other engine ÷ QDB**: above 1 means QDB is faster "
        "(🟢 QDB ≥5% faster, 🔴 QDB ≥5% slower, ⚪ within 5%).",
        "",
        f"**{tally}.**",
        "",
        *lines,
        "",
        "<details><summary>Setup</summary>",
        "",
        f"- {rounds} round(s), engine order rotated between rounds; each value is the median "
        "over rounds of the per-round median.",
        f"- Data equality checked before timing: {'yes' if data.get('verified') else 'no'}.",
        "- QDB and ArcticDB on LMDB (100k rows x 127 columns per segment, LZ4); DuckDB on a "
        "database file, one table per symbol. DuckDB has no versions or per-symbol metadata, "
        "so those rows are n/a.",
        f"- {env.get('cpu')} ({env.get('cpus')} CPUs), {env.get('platform')}, "
        f"Python {env.get('python')}.",
        f"- pandas {env.get('pandas')}, pyarrow {env.get('pyarrow')}, polars {env.get('polars')}, "
        f"NumPy {env.get('numpy')}.",
        "- Shared CI runners are noisy: treat differences under ~10% as noise.",
        "",
        "</details>",
    ]
    if run_url:
        out += ["", f"[Workflow run and raw results]({run_url})"]
    return "\n".join(out) + "\n"


def main() -> None:
    """Print the report for the results file given on the command line."""
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("--run-url", default=None)
    args = parser.parse_args()
    print(render(json.loads(args.results.read_text()), args.run_url), end="")


if __name__ == "__main__":
    main()
