"""Summarize benchmark logs: one line per CSV file in logs/ (or the given files).

Usage:
    python -m specdec.summarize                 # all files in logs/
    python -m specdec.summarize logs/sps_*.csv  # selected files

Columns: prompts, mean total tokens/s, mean generation tokens/s, mean acceptance rate
(accepted / drafted tokens) and, for --mode schedule, the mean window size.
"""

import csv
import glob
import os
import sys


def summarize(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None

    def mean(key):
        values = [float(r[key]) for r in rows if r.get(key) not in (None, "")]
        return sum(values) / len(values) if values else None

    return {
        "prompts": len(rows),
        "total_tok_per_sec": mean("total_tok_per_sec"),
        "generate_tok_per_sec": mean("generate_tok_per_sec"),
        "acceptance_rate": mean("acceptance_rate"),
        "average_gamma": mean("average_gamma"),
    }


def fmt(value, spec):
    return "-" if value is None else format(value, spec)


def main():
    paths = sys.argv[1:] or sorted(glob.glob(os.path.join("logs", "*.csv")))
    print(f"{'log file':<90} {'n':>3} {'tok/s':>9} {'gen tok/s':>9} {'accept':>7} {'avg gamma':>9}")
    for path in paths:
        s = summarize(path)
        if s is None:
            continue
        print(
            f"{os.path.basename(path):<90} {s['prompts']:>3} "
            f"{fmt(s['total_tok_per_sec'], '9.2f')} {fmt(s['generate_tok_per_sec'], '9.2f')} "
            f"{fmt(s['acceptance_rate'], '7.3f')} {fmt(s['average_gamma'], '9.2f')}"
        )


if __name__ == "__main__":
    main()
