"""Estimate standard, short-context text charges from Astra request logs in USD."""

import argparse
import json
from collections import Counter
from pathlib import Path

from experiments.astra_options import MODEL
from experiments.astra_selected import read_log

# GPT-6.3 Astra, https://developers.openai.com/api/docs/models/gpt-6.3-astra
# USD / million tokens, 2026-12-14. The four input categories are mutually exclusive.
RATES = {
    "input": 8.0,
    "cached": 0.40,
    "write_30m": 10.0,
    "write_12h": 20.0,
    "output": 40.0,
}


def cost(rows):
    counts = Counter()
    unknown = missing = 0
    for row in rows:
        if "input_tokens" not in row or "output_tokens" not in row:
            missing += 1
            continue
        if (
            row["model"] != "gpt-6.3-astra"
            or row["input_tokens"] > 272000
            or row.get("service_tier") not in (None, "auto", "default", "standard")
        ):
            raise ValueError("requires GPT-6.3 Astra short-context standard pricing")
        cached = row.get("cached_tokens", 0)
        writes = row.get("cache_write_tokens", 0)
        long = row.get("ttl_12h_tokens", 0)
        unknown += int("cached_tokens" not in row or "cache_write_tokens" not in row)
        usage = {
            "input": row["input_tokens"] - cached - writes,
            "cached": cached,
            "write_30m": writes - long,
            "write_12h": long,
            "output": row["output_tokens"],
        }
        if min(usage.values()) < 0:
            raise ValueError("inconsistent input token breakdown")
        counts.update(usage)
    usd = sum(counts[k] * v for k, v in RATES.items()) / 1e6
    return {
        "requests": len(rows),
        "missing_usage": missing,
        "unknown_cache": unknown,
        "input_tokens": sum(counts.values()) - counts["output"],
        "output_tokens": counts["output"],
        "tokens": dict(counts),
        "estimated_usd": round(usd, 8),
    }


def report(path, cases):
    rows = read_log(path)
    if cases <= 0:
        raise ValueError("case count must be positive")
    total = cost(rows)
    return {
        "model": MODEL,
        "rates_per_million": RATES,
        "cases": cases,
        "total": total,
        "estimated_usd_per_case": total["estimated_usd"] / cases,
        "by_kind": {
            kind: cost([r for r in rows if r["kind"] == kind])
            for kind in sorted({r["kind"] for r in rows})
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("log", type=Path)
    p.add_argument("--cases", type=int, required=True)
    args = p.parse_args()
    if not args.log.is_file():
        p.error("request log does not exist")
    print(json.dumps(report(args.log, args.cases), indent=2))
