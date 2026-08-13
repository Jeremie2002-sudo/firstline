"""Pluggable completion backends for the triage agent.

Four implementations of one tiny contract (:class:`Backend`): a keyword
:class:`RuleBackend` (offline default), a scripted :class:`MockBackend` for tests,
and two real LLM callers — :class:`OllamaBackend` (local, seeded) and
:class:`GroqBackend` (hosted, key read from the environment at call time).
:func:`choose_backend` turns a spec string like ``"ollama:phi3"`` (or ``None`` /
``"auto"`` for autodetection) into a live instance.

Stdlib only: HTTP via ``urllib.request`` with explicit timeouts. Every failure
mode (connection refused, timeout, HTTP error status, non-JSON body, wrong JSON
shape) surfaces as :class:`BackendError` with a message that says what to fix.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Protocol, runtime_checkable

__all__ = [
    "Backend",
    "BackendError",
    "RuleBackend",
    "MockBackend",
    "OllamaBackend",
    "GroqBackend",
    "choose_backend",
]

#: Base URL of the local Ollama server.
OLLAMA_HOST = "http://localhost:11434"

#: Model used when an ``ollama`` spec names no model.
DEFAULT_OLLAMA_MODEL = "llama3.2"

#: Seconds allowed for one Ollama chat completion.
OLLAMA_TIMEOUT_S = 120.0

#: Groq's OpenAI-compatible chat completions endpoint.
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

#: Model used when a ``groq`` spec names no model.
DEFAULT_GROQ_MODEL = "llama-3.1-8b-instant"

#: Seconds allowed for one Groq chat completion.
GROQ_TIMEOUT_S = 120.0

#: Seconds allowed for the Ollama reachability probe during autodetection.
PROBE_TIMEOUT_S = 2.0


class BackendError(RuntimeError):
    """Raised when a backend cannot produce a completion.

    Covers connection failures, timeouts, HTTP error statuses, unparseable
    response bodies, missing API keys, and unrecognised backend specs.
    """


@runtime_checkable
class Backend(Protocol):
    """The completion contract every backend implements.

    Attributes:
        name: Stable identifier such as ``"rules"`` or ``"ollama:llama3.2"``,
            recorded on every ``TriageDecision`` this backend produces.
    """

    name: str

    def complete(self, system: str, user: str) -> str:
        """Return raw completion text for a system + user prompt pair.

        Raises:
            BackendError: on any transport, HTTP, or response-shape failure.
        """
        ...


class RuleBackend:
    """Offline keyword backend — the zero-dependency default.

    The agent detects ``name == "rules"`` and calls
    ``firstline.archetypes.rule_classify`` directly, so :meth:`complete` is never
    used in normal operation and simply refuses.
    """

    name = "rules"

    def complete(self, system: str, user: str) -> str:
        """Always raise — RuleBackend has no LLM behind it.

        Raises:
            BackendError: unconditionally; the agent should call
                ``rule_classify()`` directly when the rules backend is active.
        """
        raise BackendError(
            "RuleBackend has no completion endpoint; call rule_classify() "
            "directly when the 'rules' backend is active"
        )


class MockBackend:
    """Scripted backend for tests.

    Returns ``responses`` in order, then repeats the last one forever. The
    number of ``complete`` calls made so far is exposed as :attr:`calls`.
    """

    name = "mock"

    def __init__(self, responses: list[str]):
        """Store a private copy of the scripted responses."""
        self._responses: list[str] = list(responses)
        self.calls: int = 0

    def complete(self, system: str, user: str) -> str:
        """Return the next scripted response, repeating the final one forever.

        Raises:
            BackendError: if the backend was constructed with no responses.
        """
        if not self._responses:
            raise BackendError("MockBackend was constructed with no responses")
        index = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        return self._responses[index]


def _snippet(data: object, limit: int = 200) -> str:
    """Compact one-line preview of a response body for error messages."""
    try:
        text = json.dumps(data)
    except (TypeError, ValueError):
        text = repr(data)
    return text[:limit]


def _post_json(
    url: str,
    payload: dict,
    headers: dict[str, str] | None = None,
    timeout: float = 120.0,
) -> dict:
    """POST ``payload`` as JSON to ``url`` and return the parsed JSON object.

    Args:
        url: Full endpoint URL.
        payload: JSON-serialisable request body.
        headers: Extra request headers (``Content-Type`` is always set).
        timeout: Socket timeout in seconds, passed explicitly to ``urlopen``.

    Raises:
        BackendError: on connection failure, timeout, HTTP error status,
            a non-JSON body, or a body that is not a JSON object.
    """
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace").strip()[:300]
        except Exception:  # pragma: no cover - defensive; body may be unreadable
            pass
        raise BackendError(f"HTTP {exc.code} from {url}: {detail or exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise BackendError(f"cannot reach {url} ({exc.reason}); is the server running?") from exc
    except (TimeoutError, OSError) as exc:
        raise BackendError(f"request to {url} failed: {exc}") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise BackendError(f"non-JSON response from {url}: {raw[:200]!r}") from exc
    if not isinstance(data, dict):
        raise BackendError(f"expected a JSON object from {url}, got: {raw[:200]!r}")
    return data


class OllamaBackend:
    """Local Ollama chat backend (``POST /api/chat``), seeded for reproducibility.

    Sends ``stream: false`` with ``options: {"temperature": 0.2, "seed": <seed>}``
    so the same prompts and seed give stable output where the model supports it.
    """

    def __init__(
        self,
        model: str = DEFAULT_OLLAMA_MODEL,
        seed: int = 0,
        host: str = OLLAMA_HOST,
        timeout: float = OLLAMA_TIMEOUT_S,
    ):
        """Configure the target model, sampling seed, server host, and timeout."""
        self.model = model
        self.seed = seed
        self.host = host.rstrip("/")
        self.timeout = timeout
        self.name = f"ollama:{model}"

    def complete(self, system: str, user: str) -> str:
        """Run one non-streaming chat completion and return the reply text.

        Raises:
            BackendError: if the server is unreachable, answers with an error
                status, or the response is missing ``message.content``.
        """
        url = f"{self.host}/api/chat"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "options": {"temperature": 0.2, "seed": self.seed},
        }
        data = _post_json(url, payload, timeout=self.timeout)
        message = data.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise BackendError(f"Ollama response from {url} missing message.content: {_snippet(data)}")
        return content


class GroqBackend:
    """Hosted Groq backend via the OpenAI-compatible chat completions API.

    The API key is read from ``GROQ_API_KEY`` at *call* time, so exporting the
    key after construction works and the key is never stored on the instance.
    """

    def __init__(self, model: str = DEFAULT_GROQ_MODEL, timeout: float = GROQ_TIMEOUT_S):
        """Configure the target model and request timeout."""
        self.model = model
        self.timeout = timeout
        self.name = f"groq:{model}"

    def complete(self, system: str, user: str) -> str:
        """Run one chat completion at temperature 0.2 and return the reply text.

        Raises:
            BackendError: if ``GROQ_API_KEY`` is unset/blank, the request fails,
                or the response is missing ``choices[0].message.content``.
        """
        api_key = os.environ.get("GROQ_API_KEY", "").strip()
        if not api_key:
            raise BackendError(
                "GROQ_API_KEY is not set; export it, or choose another backend "
                "(e.g. FIRSTLINE_BACKEND=rules or ollama)"
            )
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0.2,
        }
        data = _post_json(
            GROQ_URL,
            payload,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=self.timeout,
        )
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise BackendError(
                f"Groq response missing choices[0].message.content: {_snippet(data)}"
            ) from exc
        if not isinstance(content, str):
            raise BackendError(f"Groq returned non-string content: {_snippet(data)}")
        return content


def _ollama_reachable(timeout: float = PROBE_TIMEOUT_S) -> bool:
    """Return True if a local Ollama server answers ``GET /api/tags`` in time.

    Used only by :func:`choose_backend` autodetection; any exception (connection
    refused, timeout, DNS...) simply means "not reachable".
    """
    try:
        with urllib.request.urlopen(f"{OLLAMA_HOST}/api/tags", timeout=timeout) as response:
            return 200 <= getattr(response, "status", 200) < 300
    except Exception:
        return False


def choose_backend(spec: str | None = None, seed: int = 0) -> Backend:
    """Turn a backend spec into a live backend instance.

    Args:
        spec: One of ``"rules"``, ``"mock"``, ``"ollama"``, ``"ollama:<model>"``,
            ``"groq"``, ``"groq:<model>"``, ``"auto"``, or ``None``.
        seed: Sampling seed forwarded to :class:`OllamaBackend`.

    ``None`` consults the ``FIRSTLINE_BACKEND`` environment variable first; a
    value of ``"auto"`` (from either source, case-insensitive) or an empty spec
    triggers autodetection: Groq if ``GROQ_API_KEY`` is set, else Ollama if a
    local server answers ``GET /api/tags`` within 2 seconds, else rules.

    Raises:
        BackendError: for an unrecognised spec.
    """
    resolved = spec
    if resolved is None:
        resolved = os.environ.get("FIRSTLINE_BACKEND", "")
    resolved = resolved.strip()
    if not resolved or resolved.lower() == "auto":
        if os.environ.get("GROQ_API_KEY", "").strip():
            return GroqBackend()
        if _ollama_reachable():
            return OllamaBackend(seed=seed)
        return RuleBackend()
    kind, _, model = resolved.partition(":")
    kind = kind.strip().lower()
    model = model.strip()
    if kind == "rules":
        return RuleBackend()
    if kind == "mock":
        return MockBackend([])
    if kind == "ollama":
        return OllamaBackend(model=model or DEFAULT_OLLAMA_MODEL, seed=seed)
    if kind == "groq":
        return GroqBackend(model=model or DEFAULT_GROQ_MODEL)
    raise BackendError(
        f"unknown backend spec {resolved!r}; expected one of: "
        "rules, mock, ollama[:model], groq[:model], auto"
    )
