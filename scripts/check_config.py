"""Validate configuration; optionally probe service identities over direct connections."""

import argparse
import os

from inference.config import model_path, validate_runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--judge", action="store_true")
    parser.add_argument("--probe", action="store_true", help="Send authenticated GET /models requests")
    args = parser.parse_args()
    validate_runtime(model_path(), judge=args.judge)
    print("Configuration and local tokenizer: OK (API keys are not printed)")
    if not args.probe:
        return
    import httpx
    services = [("agent", "AGENT_API_BASE_URL", "AGENT_API_KEY", "MODEL_NAME"),
                ("summary", "SUMMARY_API_BASE", "SUMMARY_API_KEY", "SUMMARY_MODEL_NAME")]
    if args.judge:
        services.append(("judge", "JUDGE_API_BASE", "JUDGE_API_KEY", "JUDGE_MODEL_NAME"))
    with httpx.Client(trust_env=False, timeout=15) as client:
        for label, url_key, key_key, model_key in services:
            url = os.getenv(url_key, "http://127.0.0.1:8000/v1").rstrip("/")
            response = client.get(url + "/models", headers={"Authorization": "Bearer " + os.getenv(key_key, "EMPTY")})
            response.raise_for_status()
            names = {row["id"] for row in response.json()["data"]}
            expected = os.getenv(model_key, "davinciSearcher-35B")
            if expected not in names:
                raise SystemExit(f"{label}: configured model {expected!r} is absent from /models")
            print(f"{label}: model identity OK")
    print("Model routes verified. Search/extraction and SandboxFusion are exercised by the example.")


if __name__ == "__main__":
    main()
