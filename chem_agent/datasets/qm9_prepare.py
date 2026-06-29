from __future__ import annotations

import argparse
from pathlib import Path

from .qm9 import download_qm9_csv, iter_qm9_rows, sample_rows, write_jsonl


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--n", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache_dir", type=str, default=None)
    parser.add_argument(
        "--tasks",
        type=str,
        default="mu,alpha,homo,lumo,gap,r2,zpve,cv,u0,u298,h298,g298",
    )
    args = parser.parse_args(argv)

    tasks = [t.strip() for t in str(args.tasks).split(",") if t.strip()]
    csv_path = download_qm9_csv(args.cache_dir)
    rows = iter_qm9_rows(csv_path, tasks=tasks)
    sampled = sample_rows(rows, n=int(args.n), seed=int(args.seed))
    write_jsonl(Path(args.out), sampled, request_properties=tasks)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

