"""Hash'li JSONL günlüğünden model veya ağ erişimi olmadan README tablosunu üretir."""

import argparse
import sys
from pathlib import Path

from rcc.ablation import read_runs, render_table, update_readme


ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "artifacts/ablation_runs.jsonl")
    parser.add_argument("--readme", type=Path, default=ROOT / "README.md")
    args = parser.parse_args(argv)
    try:
        rows = read_runs(args.runs)
        update_readme(args.readme, rows)
        print(render_table(rows))
    except Exception as exc:
        print(f"Tablo üretilemedi: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
