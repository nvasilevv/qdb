"""Render compare_arcticdb.py (and optional S3/R2 capability/perf) results as Markdown.

Usage:
    python benchmarks/render_comparison.py results.json [--run-url URL] \\
        [--s3-capabilities s3_capabilities.json] [--s3-results s3_results.json] > report.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

MARKER = "<!-- qdb-perf-comparison -->"
NAMES = {
    "qdb": "QDB",
    "qdb-s3": "QDB (S3)",
    "qdb-r2": "QDB (R2)",
    "arcticdb": "ArcticDB",
    "arcticdb-s3": "ArcticDB (S3)",
    "duckdb": "DuckDB",
    "parquet": "Parquet",
}


def _base_engine(engine: str) -> str:
    return engine.split("-", 1)[0]


def _baseline(engines: list[str]) -> str:
    for candidate in ("qdb", "qdb-s3", "qdb-r2"):
        if candidate in engines:
            return candidate
    raise SystemExit("results must include qdb, qdb-s3 or qdb-r2 to compare against")


def fmt(op: str, value: float | None) -> str:
    """Format a value as ms with adaptive precision, MB for disk sizes, n/a when missing."""
    if value is None:
        return "n/a"
    if "MB" in op:
        return f"{value:.1f}"
    ms = value * 1000
    return f"{ms:.0f}" if ms >= 100 else f"{ms:.1f}" if ms >= 10 else f"{ms:.2f}"


def table(
    first: str,
    rows: list[str],
    values: dict[str, dict],
    label,
    fmt_value,
    baseline: str = "qdb",
) -> tuple[list[str], dict[str, int], dict[str, int]]:
    """Markdown table of ``values[column][row]`` with each other column's ratio to ``baseline``
    (lowest value in bold), and per column the rows ``baseline`` is at least as low as it and
    the rows compared.
    """
    columns = list(values)
    others = [c for c in columns if c != baseline]
    base_name = NAMES.get(baseline, baseline)
    header = [
        first,
        *(label(c) for c in columns),
        *(f"{NAMES.get(c, c)} ÷ {base_name}" for c in others),
    ]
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
        q = row_values.get(baseline)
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


def _label(engine: str, env: dict) -> str:
    ver = env.get(engine) or env.get(_base_engine(engine)) or ""
    return f"{NAMES.get(engine, engine)} {ver}".strip()


def _storage_block(
    storage: dict, env: dict, baseline: str, heading: str, caption: str
) -> list[str]:
    datasets = list(dict.fromkeys(d for sizes in storage.values() for d in sizes))
    storage_lines, _, _ = table(
        "Dataset",
        datasets,
        storage,
        lambda c: f"Parquet (pyarrow {env.get('pyarrow')})" if c == "parquet" else _label(c, env),
        lambda _, v: "n/a" if v is None else f"{v:.1f}",
        baseline=baseline,
    )
    return ["", heading, "", caption, "", *storage_lines]


def render_s3_capabilities(caps: dict) -> list[str]:
    """Render the local S3/R2 capability verification results as a Markdown section."""
    schemes = caps.get("schemes") or ["s3", "r2"]
    checks = caps.get("checks") or []
    by_name: dict[str, dict[str, dict]] = {}
    for item in checks:
        by_name.setdefault(item["name"], {})[item["scheme"]] = item

    header = ["Capability", *(f"`{s}://`" for s in schemes), "Notes"]
    lines = ["| " + " | ".join(header) + " |", "|---|" + ":---:|" * len(schemes) + "---|"]
    for name, per_scheme in by_name.items():
        cells = [f"`{name}`"]
        notes: list[str] = []
        for s in schemes:
            entry = per_scheme.get(s)
            if entry is None:
                cells.append("—")
                continue
            icon = "✅" if entry["ok"] else "❌"
            ms = entry["seconds"] * 1000
            cells.append(f"{icon} {ms:.0f} ms")
            detail = entry.get("detail", "")
            if detail and detail not in notes:
                notes.append(detail if len(per_scheme) == 1 else f"{s}: {detail}")
        # Collapse identical notes across s3/r2 when they carry the same static summary.
        unique_raw = list(
            dict.fromkeys(e.get("detail", "") for e in per_scheme.values() if e.get("detail"))
        )
        note_text = unique_raw[0] if len(unique_raw) == 1 else "; ".join(notes)
        cells.append(note_text.replace("|", "\\|"))
        lines.append("| " + " | ".join(cells) + " |")

    passed = caps.get("passed", 0)
    total = passed + caps.get("failed", 0)
    server = caps.get("server", "local S3")
    return [
        "## S3 / R2 capabilities (local emulator)",
        "",
        f"**{passed}/{total} checks passed** against local `{server}` "
        "(no AWS or Cloudflare accounts).",
        "",
        *lines,
    ]


def render_s3_results(data: dict) -> list[str]:
    """Render an S3/R2 comparison results file as a Markdown section."""
    env = data["environment"]
    summary = data["summary"]
    engines = data.get("engines") or list(summary)
    baseline = _baseline(engines)
    others = [e for e in engines if e != baseline]
    ops = list(dict.fromkeys(op for e in engines for op in summary[e]))
    base_name = NAMES.get(baseline, baseline)

    lines, wins, compared = table(
        "Operation",
        ops,
        {e: summary[e] for e in engines},
        lambda e: _label(e, env),
        fmt,
        baseline=baseline,
    )
    storage = data.get("storage")
    if storage:
        lines += _storage_block(
            storage,
            env,
            baseline,
            "### Object storage size (S3 / R2)",
            f"MB of stored objects after writing each dataset alone into a fresh S3/R2 prefix "
            f"(lower is better; smallest in bold). **Ratio = other ÷ {base_name}**: above 1 "
            f"means {base_name} stores it smaller.",
        )

    tally = ", ".join(
        f"{base_name} at least as fast as {NAMES.get(e, e)} in {wins[e]}/{compared[e]}"
        for e in others
    )
    server = data.get("s3_server", "local S3")
    rounds = len(next(iter(data["rounds"].values()), []))
    heading = f"## S3 / R2 performance: {_label(baseline, env)}" + (
        f" vs {' vs '.join(_label(e, env) for e in others)}" if others else ""
    )
    out = [
        heading,
        "",
        f"Run against local `{server}` (no AWS or Cloudflare accounts; {rounds} round(s), "
        f"data equality verified: {'yes' if data.get('verified') else 'no'}). "
        f"**Ratio = other ÷ {base_name}**: above 1 means {base_name} is faster.",
    ]
    if tally:
        out += ["", f"**{tally}.**"]
    out += ["", *lines]
    return out


def render(
    data: dict,
    run_url: str | None,
    *,
    s3_capabilities: dict | None = None,
    s3_results: dict | None = None,
) -> str:
    """Build the Markdown report from a results file and optional S3/R2 reports."""
    env = data["environment"]
    summary = data["summary"]
    engines = data.get("engines") or list(summary)
    baseline = _baseline(engines)
    others = [e for e in engines if e != baseline]
    ops = list(dict.fromkeys(op for e in engines for op in summary[e]))
    base_name = NAMES.get(baseline, baseline)
    is_s3_primary = data.get("storage_backend") == "s3"

    lines, wins, compared = table(
        "Operation",
        ops,
        {e: summary[e] for e in engines},
        lambda e: _label(e, env),
        fmt,
        baseline=baseline,
    )
    storage = data.get("storage")
    if storage:
        heading = "### Object storage size (S3 / R2)" if is_s3_primary else "### Storage on disk"
        caption = (
            f"MB of stored objects after writing each dataset alone into a fresh S3/R2 prefix "
            f"(lower is better; smallest in bold). **Ratio = other ÷ {base_name}**: above 1 "
            f"means {base_name} stores it smaller."
            if is_s3_primary
            else f"MB on disk after writing each dataset alone into a fresh library (lower is "
            f"better; smallest in bold). **Ratio = other ÷ {base_name}**: above 1 means "
            f"{base_name} stores it smaller."
        )
        lines += _storage_block(storage, env, baseline, heading, caption)

    source = data.get("source") or {}
    rev = (source.get("revision") or "unknown")[:12]
    rounds = len(next(iter(data["rounds"].values()), []))
    tally = ", ".join(
        f"{base_name} at least as fast as {NAMES.get(e, e)} in {wins[e]}/{compared[e]}"
        for e in others
    )
    title_suffix = " vs ".join(_label(e, env) for e in others)
    title = f"## Performance comparison: {base_name}" + (
        f" vs {title_suffix}" if title_suffix else ""
    )
    out = [
        MARKER,
        title,
        "",
        f"QDB at `{rev}`. Times are milliseconds (lower is better; fastest in bold). "
        f"**Ratio = other engine ÷ {base_name}**: above 1 means {base_name} is faster "
        f"(🟢 {base_name} ≥5% faster, 🔴 {base_name} ≥5% slower, ⚪ within 5%).",
    ]
    if tally:
        out += ["", f"**{tally}.**"]
    out += ["", *lines]

    if s3_capabilities:
        out += ["", *render_s3_capabilities(s3_capabilities)]
    if s3_results:
        out += ["", *render_s3_results(s3_results)]

    setup_lines = [
        f"- {rounds} round(s), engine order rotated between rounds; each value is the median "
        "over rounds of the per-round median.",
        f"- Data equality checked before timing: {'yes' if data.get('verified') else 'no'}.",
    ]
    if is_s3_primary:
        setup_lines.append(
            f"- Local S3-compatible server (`{data.get('s3_server', 'local S3')}`, no cloud "
            "accounts): QDB via `s3://` and `r2://`, ArcticDB via path-style `s3://` "
            "(100k rows x 127 columns per segment, LZ4)."
        )
        setup_lines.append(
            "- Object storage size: sum of stored S3 object payload bytes per dataset; "
            "Parquet is `DataFrame.to_parquet` file byte size (snappy)."
        )
    else:
        setup_lines.append(
            "- QDB and ArcticDB on LMDB (100k rows x 127 columns per segment, LZ4); DuckDB on a "
            "database file, one table per symbol. DuckDB has no versions or per-symbol metadata, "
            "so those rows are n/a."
        )
        setup_lines.append(
            "- Storage: allocated disk blocks of each engine's directory (DuckDB checkpointed), "
            "measured once; Parquet is `DataFrame.to_parquet` with pyarrow defaults (snappy)."
        )
    if s3_capabilities or s3_results:
        srv = (s3_results or {}).get("s3_server") or (s3_capabilities or {}).get("server", "local")
        setup_lines.append(
            f"- S3 / R2 suite: local `{srv}` (loopback, `--region auto`, no AWS or Cloudflare "
            "accounts). Object storage sizes sum exact stored object payload bytes."
        )
    setup_lines += [
        f"- {env.get('cpu')} ({env.get('cpus')} CPUs), {env.get('platform')}, "
        f"Python {env.get('python')}.",
        f"- pandas {env.get('pandas')}, pyarrow {env.get('pyarrow')}, polars {env.get('polars')}, "
        f"NumPy {env.get('numpy')}.",
        "- Shared CI runners are noisy: treat differences under ~10% as noise.",
    ]

    out += ["", "<details><summary>Setup</summary>", "", *setup_lines, "", "</details>"]
    if run_url:
        out += ["", f"[Workflow run and raw results]({run_url})"]
    return "\n".join(out) + "\n"


def main() -> None:
    """Print the report for the results file(s) given on the command line."""
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("--run-url", default=None)
    parser.add_argument("--s3-capabilities", type=Path, default=None)
    parser.add_argument("--s3-results", type=Path, default=None)
    args = parser.parse_args()
    s3_caps = json.loads(args.s3_capabilities.read_text()) if args.s3_capabilities else None
    s3_res = json.loads(args.s3_results.read_text()) if args.s3_results else None
    print(
        render(
            json.loads(args.results.read_text()),
            args.run_url,
            s3_capabilities=s3_caps,
            s3_results=s3_res,
        ),
        end="",
    )


if __name__ == "__main__":
    main()
