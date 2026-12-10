"""Run one question and save its complete tool-use trajectory."""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inference.config import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", required=True)
    parser.add_argument("--output-dir", type=Path)
    args, remaining = parser.parse_known_args()
    now = datetime.now(timezone.utc)
    out = (args.output_dir or ROOT / "outputs" / now.strftime("%m-%d-%Y") /
           "example" / now.strftime("%H%M%S-%f")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    dataset = out / "question.jsonl"
    row = {"item_id": "example-1", "question": args.question}
    text = json.dumps(row, ensure_ascii=False) + "\n"
    if dataset.exists() and dataset.read_text() != text:
        parser.error("The output directory belongs to a different question")
    dataset.write_text(text)
    command = [sys.executable, "-m", "inference.run_inference", "--dataset", str(dataset),
               "--output-file", str(out / "trajectories.jsonl"),
               "--summary-file", str(out / "summary.json"), "--pass-k", "1", *remaining]
    subprocess.run(command, cwd=ROOT, check=True)
    result = json.loads((out / "trajectories.jsonl").read_text())
    print("\nFinal answer:\n" + result["rollouts"][0]["prediction"])
    print(f"\nFull trajectory: {out / 'trajectories.jsonl'}")


if __name__ == "__main__":
    main()
