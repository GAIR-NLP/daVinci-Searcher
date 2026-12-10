"""Convenience entrypoints with dated output directories."""

import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from inference.config import ROOT

PROTOCOLS = {
    "browsecomp": "pass@3+retry@5",
    "browsecomp_zh": "pass@3+retry@5",
    "browsecomp_plus": "pass@3+retry@5",
    "gaia": "pass@3",
    "hle": "pass@3",
    "xbench_2505": "pass@3",
    "xbench_2510": "pass@3",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("inference", "evaluation"))
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--benchmark", choices=tuple(PROTOCOLS))
    parser.add_argument("--output-dir", type=Path, help="Reuse the exact directory to resume")
    parser.add_argument("--dry-run", action="store_true")
    args, remaining = parser.parse_known_args()
    stamp = datetime.now(timezone.utc)
    out = args.output_dir or Path(os.getenv("OUTPUT_DIR", str(
        ROOT / "outputs" / stamp.strftime("%m-%d-%Y") /
        (args.benchmark or args.mode) / stamp.strftime("%H%M%S-%f")
    )))
    out = out.expanduser().resolve()
    module = "inference.run_inference" if args.mode == "inference" else "eval.run_evaluation"
    command = [sys.executable, "-m", module, "--dataset", str(args.dataset),
               "--output-file", str(out / "trajectories.jsonl"),
               "--summary-file", str(out / "summary.json")]
    if args.benchmark:
        if args.mode != "evaluation":
            parser.error("--benchmark is only valid for evaluation")
        command += ["--evaluation-protocol", PROTOCOLS[args.benchmark]]
        if args.benchmark == "browsecomp_plus":
            os.environ.update(SEARCH_BACKEND="browsecomp_plus", VISIT_BACKEND="browsecomp_plus",
                              SEARCH_TOP_K="5", SEARCH_FALLBACK_PAGES="0")
        else:
            os.environ.update(SEARCH_BACKEND="serper", VISIT_BACKEND="serper", SEARCH_TOP_K="50")
    command += remaining
    if args.dry_run:
        import shlex
        print(shlex.join(command))
        return
    print(f"Output directory: {out}", flush=True)
    os.execv(sys.executable, command)


if __name__ == "__main__":
    main()
