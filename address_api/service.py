"""
Business logic: calls the existing parser in gemma_model_1.py and turns
technical failures into clear API errors. No parsing rules live here.
"""
import logging
import time

import requests

import gemma_model_1 as gemma          # the parser: prompt, Ollama call, validation

from .config import settings

log = logging.getLogger("address_api")

# Point the parser at the configured Ollama server
gemma.OLLAMA_URL = settings.ollama_chat_url


class ParserError(Exception):
    """An error with an HTTP status code and a short code for the client."""

    def __init__(self, status_code, error, detail):
        super().__init__(detail)
        self.status_code = status_code
        self.error = error
        self.detail = detail


def resolve_model(model):
    model = (model or settings.default_model).strip()
    if model not in settings.allowed_models:
        raise ParserError(400, "model_not_allowed",
                          f"model '{model}' is not allowed. Allowed: {', '.join(settings.allowed_models)}")
    return model


def parse_address(address, model):
    """Parse one address. Returns (result dict from gemma.parse, time in ms)."""
    start = time.perf_counter()
    try:
        result = gemma.parse(address, model)
    except requests.exceptions.ConnectionError:
        raise ParserError(503, "ollama_unreachable",
                          f"cannot reach Ollama at {settings.ollama_base_url}. Is Ollama running?")
    except requests.exceptions.Timeout:
        raise ParserError(504, "ollama_timeout", "Ollama did not answer in time")
    except requests.exceptions.HTTPError as e:
        code = e.response.status_code if e.response is not None else "?"
        body = e.response.text[:300] if e.response is not None else ""
        if code == 404:
            raise ParserError(502, "model_not_installed",
                              f"model '{model}' is not installed in Ollama (run: ollama pull {model})")
        raise ParserError(502, "ollama_error", f"Ollama returned HTTP {code}: {body}")
    except (ValueError, KeyError, TypeError) as e:
        # the LLM answer was not the JSON we expected
        raise ParserError(502, "bad_llm_output", f"could not read the model output: {e}")
    elapsed_ms = int((time.perf_counter() - start) * 1000)
    log.info("parsed in %d ms with %s, %d flag(s)", elapsed_ms, model, len(result.get("flags", [])))
    return result, elapsed_ms


def installed_models():
    """Models installed in Ollama, or None if Ollama cannot be reached."""
    try:
        r = requests.get(settings.ollama_tags_url, timeout=5)
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]
    except (requests.exceptions.RequestException, ValueError):
        return None
