#!/usr/bin/env python3
"""Aggregate measured runs per base model from a published snapshot's ``public.parquet``.

The catalog-sync workflow uses this to give the prune list real run counts. The
snapshot is public; ``duckdb`` is only needed in the workflow (install it with
``python3 -m pip install duckdb``), never for the catalog itself.

Usage:
    python3 scripts/model_runs.py public.parquet --out runs.json

Output is ``{"models": [{"slug": "...", "runs": 123}, ...]}``, which is exactly
what ``sync-models.py --runs`` accepts. ``runs`` is the sum over the published
aggregate rows: one submission can appear in more than one depth bucket, so this
is an upper bound on distinct submissions. For pruning, the question is only
"has this model ever been run?", which the sum answers.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Iterable, Sequence


def summarize(rows: Iterable[Sequence[object]]) -> dict[str, object]:
    """Rows are ``(base_model, runs)``; return the ``{"models": [...]}`` payload."""
    out: list[dict[str, object]] = []
    for slug, runs in rows:
        if not slug:
            continue
        out.append({"slug": str(slug), "runs": int(runs or 0)})
    out.sort(key=lambda r: str(r["slug"]))
    return {"models": out}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Aggregate runs per base model from public.parquet.")
    p.add_argument("parquet", help="path to the snapshot's public.parquet")
    p.add_argument("--out", required=True, help="write the runs JSON here")
    args = p.parse_args(argv)

    try:
        import duckdb  # type: ignore[import-not-found]
    except ImportError:
        print("model_runs.py: duckdb is required (python3 -m pip install duckdb)", file=sys.stderr)
        return 2

    con = duckdb.connect()
    try:
        rows = con.execute(
            "SELECT base_model, SUM(runs) FROM read_parquet(?) "
            "WHERE base_model IS NOT NULL AND base_model <> '' GROUP BY 1 ORDER BY 1",
            [args.parquet],
        ).fetchall()
    finally:
        con.close()

    payload = summarize(rows)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.write("\n")
    print(f"wrote {len(payload['models'])} model run counts to {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
