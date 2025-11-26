from __future__ import annotations

import json
import re
import sys
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Set

from litellm import completion
from litellm.exceptions import BadRequestError, RateLimitError


MODEL_DECOMMISSION_FALLBACKS = {
    "groq/llama3-70b-8192": "groq/llama-3.3-70b-versatile",
    "llama3-70b-8192": "groq/llama-3.3-70b-versatile",
    "groq/llama-3.1-70b-versatile": "groq/llama-3.3-70b-versatile",
    "llama-3.1-70b-versatile": "groq/llama-3.3-70b-versatile",
}


@dataclass
class RetryEvent:
    attempt: int
    model: str
    wait_seconds: float
    message: str


RetryCallback = Callable[[RetryEvent], None]


def _resolve_decommissioned_model(current_model: str, err: BadRequestError) -> Optional[str]:
    message = str(err)
    match = re.search(r"The model `([^`]+)` has been decommissioned", message)
    candidates = []
    if match:
        reported = match.group(1)
        candidates.append(reported)
        if not reported.startswith("groq/"):
            candidates.append(f"groq/{reported}")
    candidates.append(current_model)
    for candidate in candidates:
        fallback = MODEL_DECOMMISSION_FALLBACKS.get(candidate)
        if fallback:
            return fallback
    return None


def _retry_wait_seconds(message: str) -> float:
    match = re.search(r"try again in ([0-9]+(?:\.[0-9]+)?)s", message, re.I)
    if match:
        return float(match.group(1))
    match = re.search(r"in\s+([0-9]+(?:\.[0-9]+)?)\s*seconds", message, re.I)
    if match:
        return float(match.group(1))
    return 10.0


def completion_with_retries(
    *,
    messages: List[Dict[str, object]],
    model: str,
    max_rate_limit_retries: int = 3,
    retry_callback: Optional[RetryCallback] = None,
    temperature: float = 0.0,
):
    """Call LiteLLM completion with retry/backoff logic.

    Parameters
    ----------
    messages : list of dict
        Chat completion payload.
    model : str
        Target LiteLLM model identifier.
    max_rate_limit_retries : int, default 3
        Maximum times to retry when rate limits occur.
    retry_callback : callable, optional
        Function invoked with :class:`RetryEvent` metadata.
    temperature : float, default 0.0
        Sampling temperature forwarded to LiteLLM.

    Returns
    -------
    dict
        LiteLLM completion response.
    """

    tried_models: Set[str] = set()
    current_model = model
    rate_limit_retries = 0
    while True:
        tried_models.add(current_model)
        try:
            return completion(
                model=current_model,
                messages=messages,
                temperature=temperature,
            )
        except BadRequestError as err:
            fallback_model = _resolve_decommissioned_model(current_model, err)
            if fallback_model and fallback_model not in tried_models:
                print(
                    f"Switching Groq model from {current_model} to {fallback_model} after decommission notice.",
                    file=sys.stderr,
                )
                current_model = fallback_model
                continue
            raise
        except RateLimitError as err:
            if rate_limit_retries >= max_rate_limit_retries:
                raise
            rate_limit_retries += 1
            wait_seconds = _retry_wait_seconds(str(err))
            event = RetryEvent(
                attempt=rate_limit_retries,
                model=current_model,
                wait_seconds=wait_seconds,
                message=str(err),
            )
            if retry_callback:
                retry_callback(event)
            print(
                f"Rate limit hit for {current_model}; waiting {wait_seconds:.2f}s before retry {rate_limit_retries}.",
                file=sys.stderr,
            )
            time.sleep(wait_seconds)


def parse_structured_json_response(text: str) -> Dict:
    """Parse structured JSON returned by LiteLLM, stripping wrappers.

    Parameters
    ----------
    text : str
        Raw text from the model which may include code fences or ``<think>`` tags.

    Returns
    -------
    dict
        Parsed JSON object.
    """

    text = text.strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.I | re.S)
    cleaned = re.sub(r"^```(json)?", "", text, flags=re.I).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()

    def _raise_raw_response_error(reason: str) -> None:
        sanitized = text or ""
        raise ValueError(f"{reason}\nRaw response:\n{sanitized}")

    def _parse_json_fragment(payload: str) -> Dict:
        try:
            parsed = json.loads(payload)
        except Exception:
            match = re.search(r"\{.*\}", payload, re.S)
            if not match:
                _raise_raw_response_error("LLM did not return JSON.")
            parsed = json.loads(match.group(0))
        if not isinstance(parsed, dict):
            _raise_raw_response_error(
                f"LLM response is not a JSON object (got {type(parsed).__name__})."
            )
        return parsed

    return _parse_json_fragment(cleaned)


def extract_fields_with_litellm(
    pages_md: str,
    model: str,
    *,
    prompt: str,
    max_rate_limit_retries: int = 3,
    retry_callback: Optional[RetryCallback] = None,
) -> Dict:
    """Send OCR markdown to LiteLLM and parse the structured JSON result.

    Parameters
    ----------
    pages_md : str
        Flattened OCR markdown produced by Mistral or another OCR backend.
    model : str
        LiteLLM model identifier.
    prompt : str
        System prompt describing the JSON schema.
    max_rate_limit_retries : int, default 3
        Maximum number of retry attempts when rate limits occur.
    retry_callback : callable, optional
        Hook that receives :class:`RetryEvent` metadata before sleeping.

    Returns
    -------
    dict
        Parsed JSON payload conforming to the configured schema.
    """

    resp = completion_with_retries(
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": pages_md},
        ],
        model=model,
        max_rate_limit_retries=max_rate_limit_retries,
        retry_callback=retry_callback,
    )
    text = resp["choices"][0]["message"]["content"].strip()
    return parse_structured_json_response(text)
