"""Launch SGLang in the unified Davinci-Searcher environment."""

import argparse
import os
import sys
from pathlib import Path

from .config import model_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default=model_path())
    parser.add_argument("--model", default=os.getenv("MODEL_NAME", "davinciSearcher-35B"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.getenv("AGENT_PORT", "8000")))
    parser.add_argument("--tp-size", type=int, default=2)
    parser.add_argument("--dp-size", type=int, default=1)
    parser.add_argument("--context-length", type=int, default=262144)
    parser.add_argument("--mem-fraction-static", type=float, default=0.8)
    parser.add_argument("--dry-run", action="store_true")
    args, extra = parser.parse_known_args()
    path = Path(args.model_path).expanduser().resolve()
    if not (path / "model.safetensors.index.json").is_file():
        parser.error("--model-path must point to the sharded HF checkpoint")
    command = [sys.executable, "-m", "sglang.launch_server", "--model-path", str(path),
               "--served-model-name", args.model, "--host", args.host, "--port", str(args.port),
               "--dtype", "bfloat16", "--tp-size", str(args.tp_size), "--dp-size", str(args.dp_size),
               "--context-length", str(args.context_length),
               "--mem-fraction-static", str(args.mem_fraction_static),
               "--reasoning-parser", "qwen3", "--tool-call-parser", "qwen3_coder",
               "--trust-remote-code", *extra]
    if args.dry_run:
        import shlex
        print(shlex.join(command))
        return
    os.execv(sys.executable, command)


if __name__ == "__main__":
    main()
