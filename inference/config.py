"""Portable configuration shared by the public command-line entrypoints."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
PROXY_VARIABLES = (
    "http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY",
    "all_proxy", "ALL_PROXY", "ftp_proxy", "FTP_PROXY", "no_proxy", "NO_PROXY",
)


def load_environment() -> None:
    """Load repository-local settings without overriding explicit environment values."""
    load_dotenv(os.environ.get("DAVINCI_ENV_FILE", ROOT / ".env"), override=False)
    for name in PROXY_VARIABLES:
        os.environ.pop(name, None)
    os.environ.setdefault("MAX_LLM_CALL_PER_RUN", "300")


def model_path() -> str:
    path = Path(os.getenv("MODEL_PATH", "../davinciSearcher-35B")).expanduser()
    return str((path if path.is_absolute() else ROOT / path).resolve())


def require_values(*names: str) -> None:
    missing = [name for name in names if not os.getenv(name, "").strip()
               or os.environ[name].lower().startswith(("your-", "replace-"))]
    if missing:
        raise SystemExit("Set these variables in .env or the environment: " + ", ".join(missing))


def validate_runtime(path: str, *, judge: bool = False) -> None:
    local = Path(path)
    if not all((local / name).is_file() for name in ("tokenizer.json", "tokenizer_config.json")):
        raise SystemExit("--model-path must contain the local HF tokenizer.json and tokenizer_config.json")
    search = os.getenv("SEARCH_BACKEND", "serper")
    visit = os.getenv("VISIT_BACKEND", "serper")
    if (search == "browsecomp_plus") != (visit == "browsecomp_plus"):
        raise SystemExit("BrowseComp-Plus requires both SEARCH_BACKEND and VISIT_BACKEND=browsecomp_plus")
    if search == "browsecomp_plus":
        index = os.getenv("BC_PLUS_FTS_INDEX", "")
        if not os.getenv("BC_PLUS_SEARCH_URL") and not (index and Path(index).is_file()):
            raise SystemExit("Set BC_PLUS_SEARCH_URL or a readable BC_PLUS_FTS_INDEX")
    else:
        require_values("SERPER_KEY_ID")
    if visit == "jina":
        require_values("JINA_API_KEYS")
    require_values("SUMMARY_API_BASE", "SUMMARY_API_KEY", "SUMMARY_MODEL_NAME", "SANDBOX_FUSION_ENDPOINT")
    if judge:
        validate_judge()


def validate_judge() -> None:
    require_values("JUDGE_API_BASE", "JUDGE_API_KEY", "JUDGE_MODEL_NAME")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_run_manifest(output: Path, configuration: dict) -> None:
    """Reject incompatible resumes before generation or judging sends a request."""
    path = output.with_suffix(output.suffix + ".manifest.json")
    configuration = json.loads(json.dumps(configuration, default=str))
    if path.exists():
        if json.loads(path.read_text()) != configuration:
            raise SystemExit(f"Resume configuration changed; use a new output file: {output}")
        return
    if output.exists() and output.stat().st_size:
        raise SystemExit(f"Cannot resume a nonempty ledger without its manifest: {path}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(configuration, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def run_configuration(args, *, kind: str) -> dict:
    """Save reproducibility settings, excluding all API keys."""
    parameters = vars(args).copy()
    parameters.pop("output_file", None)
    parameters.pop("summary_file", None)
    parameters.pop("run_items", None)  # Extending a frozen subset is a supported resume.
    parameters["dataset"] = str(args.dataset.resolve())
    parameters["dataset_sha256"] = file_sha256(args.dataset)
    parameters["tokenizer_sha256"] = {
        name: file_sha256(Path(args.model_path) / name)
        for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
        if (Path(args.model_path) / name).is_file()
    }
    names = (
        "AGENT_API_BASE_URL", "SUMMARY_API_BASE", "SUMMARY_MODEL_NAME",
        "JUDGE_API_BASE", "JUDGE_MODEL_NAME", "SANDBOX_FUSION_ENDPOINT",
        "SEARCH_BACKEND", "VISIT_BACKEND", "SEARCH_TOP_K", "SEARCH_FALLBACK_PAGES",
        "SEARCH_CONNECT_TIMEOUT", "SEARCH_READ_TIMEOUT", "MAX_LLM_CALL_PER_RUN",
        "BC_PLUS_FTS_INDEX", "BC_PLUS_SEARCH_URL", "VISIT_SERVER_TIMEOUT",
        "VISIT_EXTRACT_TIMEOUT", "VISIT_EXTRACT_MAX_RETRIES", "VISIT_SERVER_MAX_RETRIES",
    )
    return {"schema": 1, "kind": kind, "parameters": parameters,
            "environment": {name: os.getenv(name) for name in names},
            "implementation": {str(p.relative_to(ROOT)): file_sha256(p)
                               for folder in ("inference", "eval")
                               for p in sorted((ROOT / folder).glob("*.py"))}}
