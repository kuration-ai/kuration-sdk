"""kur-hub-export: a curate job and hand-off manifest from a Hugging Face dataset.

    kur hub-export org/name --out request/
    kur-curate request/job.json

Reads the dataset's public Hub metadata (set HF_TOKEN for a gated dataset), applies Kuration's
compatibility rules, and writes `job.json` and `handoff.json` under `--out`. No data is
downloaded; the job reads the Hub at the pinned commit when it runs. LeRobot v2/v3 only.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ._common import cli_run, json_document


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Write a curate job and hand-off manifest for a Hugging Face dataset.")
    ap.add_argument("dataset", help="org/name, hf:org/name or hf__org__name.")
    ap.add_argument("--out", required=True, metavar="DIR",
                    help="Directory to write job.json and handoff.json into.")
    ap.add_argument("--dataset-out", default="curated", metavar="DIR",
                    help="Dataset directory the job writes to (default: curated).")
    ap.add_argument("--window", type=int, default=64, help="Window length in steps.")
    ap.add_argument("--stride", type=int, help="Window stride (default: the window length).")
    ap.add_argument("--train-hours", type=float, default=1.0, help="Train budget in hours.")
    ap.add_argument("--approve", metavar="NAME",
                    help="Record that NAME approved the dataset's license for internal use.")
    ap.add_argument("--note", default="", help="Note stored with the approval.")
    ap.add_argument("--force", action="store_true", help="Overwrite existing files.")
    ap.add_argument("--debug", action="store_true", help="Show full tracebacks on failure.")
    args = ap.parse_args()

    def body():
        from ..hub_export import export
        if args.window < 1 or (args.stride is not None and args.stride < 1):
            raise ValueError("--window and --stride must be positive integers")
        out = Path(args.out)
        targets = [out / "job.json", out / "handoff.json"]
        if not args.force and (taken := [str(t) for t in targets if t.exists()]):
            raise ValueError(f"{', '.join(taken)} already exists; pass --force to overwrite")
        job, manifest = export(args.dataset, out=args.dataset_out, train_hours=args.train_hours,
                               window=args.window, stride=args.stride,
                               approved_by=args.approve, note=args.note)
        out.mkdir(parents=True, exist_ok=True)
        targets[0].write_text(json_document(job, label="job"))
        targets[1].write_text(json_document(manifest, label="manifest"))
        entry = manifest["datasets"][0]
        print(f"wrote {targets[0]}\nwrote {targets[1]}\n"
              f"dataset: {entry['dataset_id']} at {entry['access']['revision'][:12]}\n"
              f"license: {entry['license']['spdx'] or 'not stated'} (use: {entry['use']})\n"
              f"next: kur-curate {targets[0]}")

    cli_run(body, debug=args.debug)


if __name__ == "__main__":
    main()
