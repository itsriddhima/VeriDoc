"""Optionally benchmark generation APIs using only synthetic cases and env keys."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from benchmark_utils import evaluate_provider_response, load_json, write_json


ROOT = Path(__file__).resolve().parents[1]
CANDIDATES_PATH = ROOT / "config" / "provider_candidates.json"
CASES_PATH = ROOT / "config" / "provider_cases.json"
SYSTEM_PROMPT = (
    "Revise the supplied answer using only the supplied evidence. Correct unsupported "
    "or contradicted details, preserve supported information, and do not add facts. "
    "Return only a JSON object with exactly these string/list fields: "
    '{"corrected_answer":"...","evidence_quotes":["exact evidence quote"]}.'
)
FREE_TIER_CONFIRMATION_VARIABLE = "VERIDOC_BENCHMARK_FREE_TIER_CONFIRMED"


def build_user_prompt(case: dict[str, Any]) -> str:
    """Build identical, privacy-safe task content for both providers."""
    return json.dumps(
        {
            "question": case["question"],
            "original_answer": case["original_answer"],
            "evidence": case["evidence"],
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


def request_provider(
    provider: dict[str, Any],
    api_key: str,
    case: dict[str, Any],
    timeout_seconds: float,
) -> tuple[str | None, int | None, str | None]:
    """Make one HTTPS request; never retry or log credential values."""
    user_prompt = build_user_prompt(case)
    if provider["key"] == "groq":
        request_url = provider["endpoint"]
        payload = {
            "model": provider["model_id"],
            "temperature": 0,
            "max_completion_tokens": 600,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
    elif provider["key"] == "gemini":
        request_url = provider["endpoint"].format(model=provider["model_id"])
        payload = {
            "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0,
                "maxOutputTokens": 600,
                "responseMimeType": "application/json",
            },
        }
        headers = {
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
        }
    else:
        raise ValueError(f"Unknown provider key: {provider['key']}")

    request = urllib.request.Request(
        request_url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            response_body = json.loads(response.read().decode("utf-8"))
            http_status = response.status
    except urllib.error.HTTPError as exc:
        return None, exc.code, f"http_{exc.code}"
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        return None, None, type(exc).__name__

    try:
        if provider["key"] == "groq":
            content = response_body["choices"][0]["message"]["content"]
        else:
            content = response_body["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError, TypeError):
        return None, http_status, "response_content_missing"

    if not isinstance(content, str):
        return None, http_status, "response_content_not_text"
    return content, http_status, None


def parse_response(raw_response: str | None) -> Any:
    if raw_response is None:
        return None
    try:
        parsed = json.loads(raw_response)
    except json.JSONDecodeError:
        return None
    if (
        not isinstance(parsed, dict)
        or set(parsed) != {"corrected_answer", "evidence_quotes"}
    ):
        return None
    return parsed


def run(timeout_seconds: float) -> dict[str, Any]:
    candidates = load_json(CANDIDATES_PATH)["providers"]
    cases = load_json(CASES_PATH)
    provider_results = []
    free_tier_confirmed = (
        os.environ.get(FREE_TIER_CONFIRMATION_VARIABLE, "").strip() == "1"
    )

    for provider in candidates:
        api_key = os.environ.get(provider["credential_environment_variable"])
        if not api_key:
            provider_results.append(
                {
                    "provider": provider["display_name"],
                    "provider_key": provider["key"],
                    "model_id": provider["model_id"],
                    "status": "skipped_missing_credentials",
                    "credential_variable": provider[
                        "credential_environment_variable"
                    ],
                    "cases": [
                        {
                            "case_id": case["case_id"],
                            "status": "skipped_missing_credentials",
                        }
                        for case in cases
                    ],
                }
            )
            continue
        if not free_tier_confirmed:
            provider_results.append(
                {
                    "provider": provider["display_name"],
                    "provider_key": provider["key"],
                    "model_id": provider["model_id"],
                    "status": "skipped_free_tier_confirmation_required",
                    "confirmation_variable": FREE_TIER_CONFIRMATION_VARIABLE,
                    "cases": [
                        {
                            "case_id": case["case_id"],
                            "status": "skipped_free_tier_confirmation_required",
                        }
                        for case in cases
                    ],
                }
            )
            continue

        provider_result = {
            "provider": provider["display_name"],
            "provider_key": provider["key"],
            "model_id": provider["model_id"],
            "status": "completed",
            "cases": [],
        }
        stop_reason = None
        for case in cases:
            if stop_reason:
                provider_result["cases"].append(
                    {
                        "case_id": case["case_id"],
                        "status": "skipped_after_provider_error",
                        "error": stop_reason,
                    }
                )
                continue

            started = time.perf_counter()
            raw_response, http_status, error = request_provider(
                provider,
                api_key,
                case,
                timeout_seconds,
            )
            latency_ms = (time.perf_counter() - started) * 1000
            parsed_response = parse_response(raw_response)
            case_status = "completed" if error is None else "failed"
            evaluation = evaluate_provider_response(
                parsed_response,
                raw_response or "",
                case,
            )
            provider_result["cases"].append(
                {
                    "case_id": case["case_id"],
                    "status": case_status,
                    "latency_ms": latency_ms,
                    "http_status": http_status,
                    "error": error,
                    "response_valid": evaluation["response_valid"],
                    "evaluation": evaluation,
                    "response": raw_response,
                }
            )
            if error is not None:
                provider_result["status"] = "incomplete"
                stop_reason = error

        provider_results.append(provider_result)

    return {
        "status": "completed",
        "run_started_at_utc": datetime.now(timezone.utc).isoformat(),
        "case_count": len(cases),
        "providers": provider_results,
        "privacy_note": "Only synthetic cases from provider_cases.json were sent.",
        "retry_policy": "No retries; provider stops after its first request error.",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=float, default=45.0)
    arguments = parser.parse_args()

    if arguments.timeout_seconds <= 0:
        parser.error("--timeout-seconds must be positive.")
    try:
        result = run(arguments.timeout_seconds)
    except Exception as exc:
        result = {
            "status": "failed",
            "error": {"type": type(exc).__name__, "message": str(exc)},
            "providers": [],
        }
        write_json(arguments.output, result)
        print(
            f"Provider benchmark failed: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1

    write_json(arguments.output, result)
    for provider in result["providers"]:
        print(f"{provider['provider']} ({provider['model_id']}): {provider['status']}")
    return 1 if any(item["status"] == "incomplete" for item in result["providers"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
