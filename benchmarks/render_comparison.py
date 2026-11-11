"""Render a compare_arcticdb.py results file as a Markdown report (used for the PR comment).

Usage:
    python benchmarks/render_comparison.py results.json [--run-url URL] > report.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

MARKER = "<!-- qdb-perf-comparison -->"
NAMES = {"qdb": "QDB", "arcticdb": "ArcticDB", "duckdb": "DuckDB", "parquet": "Parquet"}


def fmt(op: str, value: float | None) -> str:
    """Format a value as ms with adaptive precision, MB for disk sizes, n/a when missing."""
    if value is None:
        return "n/a"
    if "MB" in op:
        return f"{value:.1f}"
    ms = value * 1000
    return f"{ms:.0f}" if ms >= 100 else f"{ms:.1f}" if ms >= 10 else f"{ms:.2f}"


def table(
    first: str, rows: list[str], values: dict[str, dict], label, fmt_value
) -> tuple[list[str], dict[str, int], dict[str, int]]:
    """Markdown table of ``values[column][row]`` with each other column's ratio to QDB (lowest
    value in bold), and per column the rows QDB is at least as low as it and the rows compared.
    """
    columns = list(values)
    others = [c for c in columns if c != "qdb"]
    header = [first, *(label(c) for c in columns), *(f"{NAMES.get(c, c)} ÷ QDB" for c in others)]
    lines = ["| " + " | ".join(header) + " |", "|---|" + "---:|" * (len(header) - 1)]
    wins = dict.fromkeys(others, 0)
    compared = dict.fromkeys(others, 0)
    for row in rows:
        row_values = {c: values[c].get(row) for c in columns}
        present = {c: v for c, v in row_values.items() if v is not None}
        best = min(present, key=present.get) if len(present) > 1 else None
        cells = [row]
        for c in columns:
            text = fmt_value(row, row_values[c])
            cells.append(f"**{text}**" if c == best else text)
        q = row_values.get("qdb")
        for c in others:
            v = row_values[c]
            if q is None or v is None or q == 0:
                cells.append("n/a")
                continue
            ratio = v / q
            compared[c] += 1
            wins[c] += ratio >= 1
            mark = "🟢" if ratio >= 1.05 else "🔴" if ratio < 0.95 else "⚪"
            cells.append(f"{ratio:.2f}x {mark}")
        lines.append("| " + " | ".join(cells) + " |")
    return lines, wins, compared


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

    lines, wins, compared = table("Operation", ops, {e: summary[e] for e in engines}, label, fmt)
    storage = data.get("storage")
    if storage:
        datasets = list(dict.fromkeys(d for sizes in storage.values() for d in sizes))
        storage_lines, _, _ = table(
            "Dataset",
            datasets,
            storage,
            lambda c: f"Parquet (pyarrow {env.get('pyarrow')})" if c == "parquet" else label(c),
            lambda _, v: "n/a" if v is None else f"{v:.1f}",
        )
        lines += [
            "",
            "### Storage on disk",
            "",
            "MB on disk after writing each dataset alone into a fresh library (lower is better; "
            "smallest in bold). **Ratio = other ÷ QDB**: above 1 means QDB stores it smaller.",
            "",
            *storage_lines,
        ]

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
        f"QDB at `{rev}`. Times are milliseconds (lower is better; fastest in bold). "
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
        "- Storage: allocated disk blocks of each engine's directory (DuckDB checkpointed), "
        "measured once; Parquet is `DataFrame.to_parquet` with pyarrow defaults (snappy).",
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
