"""Tests for firstline.backends.

Offline by default: all HTTP is exercised through a fake ``urllib.request.urlopen``
and the Ollama reachability probe is monkeypatched. The single live test at the
bottom carries ``@pytest.mark.ollama`` and is deselected by default.
"""
from __future__ import annotations

import io
import json
import urllib.error
import urllib.request

import pytest

from firstline import backends
from firstline.backends import (
    Backend,
    BackendError,
    GroqBackend,
    MockBackend,
    OllamaBackend,
    RuleBackend,
    choose_backend,
)

# ---------------------------------------------------------------------------
# fakes and fixtures
# ---------------------------------------------------------------------------


class FakeResponse:
    """Minimal context-manager stand-in for an http.client.HTTPResponse."""

    def __init__(self, body: bytes, status: int = 200):
        self._body = body
        self.status = status

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *exc_info: object) -> bool:
        return False


class FakeUrlopen:
    """Callable stand-in for urllib.request.urlopen that records every call.

    Returns a canned response body, or raises ``exc`` if one was given.
    """

    def __init__(self, body: bytes = b"{}", status: int = 200, exc: Exception | None = None):
        self.body = body
        self.status = status
        self.exc = exc
        self.calls: list[tuple[object, float | None]] = []

    def __call__(self, request: object, timeout: float | None = None) -> FakeResponse:
        self.calls.append((request, timeout))
        if self.exc is not None:
            raise self.exc
        return FakeResponse(self.body, self.status)


def ollama_body(content: str = "hello") -> bytes:
    return json.dumps({"message": {"content": content}}).encode("utf-8")


def groq_body(content: str = "hello") -> bytes:
    return json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8")


def sent_payload(fake: FakeUrlopen) -> dict:
    request, _ = fake.calls[0]
    return json.loads(request.data.decode("utf-8"))


@pytest.fixture()
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """Environment with no backend-related variables set."""
    monkeypatch.delenv("FIRSTLINE_BACKEND", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    return monkeypatch


@pytest.fixture()
def no_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail the test if choose_backend touches the Ollama reachability probe."""

    def boom(*args: object, **kwargs: object) -> bool:
        raise AssertionError("the Ollama probe should not have been called")

    monkeypatch.setattr(backends, "_ollama_reachable", boom)


@pytest.fixture()
def no_network(monkeypatch: pytest.MonkeyPatch) -> FakeUrlopen:
    """Fail loudly if any real urlopen call is attempted."""
    fake = FakeUrlopen(exc=AssertionError("network should not have been touched"))
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    return fake


# ---------------------------------------------------------------------------
# protocol and error type
# ---------------------------------------------------------------------------


class TestProtocolAndError:
    def test_backend_error_is_runtime_error(self) -> None:
        assert issubclass(BackendError, RuntimeError)
        with pytest.raises(RuntimeError):
            raise BackendError("boom")

    def test_all_backends_satisfy_protocol(self) -> None:
        instances = [
            RuleBackend(),
            MockBackend(["x"]),
            OllamaBackend(),
            GroqBackend(),
        ]
        for instance in instances:
            assert isinstance(instance, Backend)
            assert isinstance(instance.name, str)
            assert callable(instance.complete)

    def test_backend_names(self) -> None:
        assert RuleBackend().name == "rules"
        assert MockBackend([]).name == "mock"
        assert OllamaBackend().name == "ollama:llama3.2"
        assert GroqBackend().name == "groq:llama-3.1-8b-instant"


# ---------------------------------------------------------------------------
# RuleBackend
# ---------------------------------------------------------------------------


class TestRuleBackend:
    def test_complete_raises_backend_error(self) -> None:
        with pytest.raises(BackendError) as excinfo:
            RuleBackend().complete("system", "user")
        assert "rule_classify" in str(excinfo.value)

    def test_complete_never_touches_network(self, no_network: FakeUrlopen) -> None:
        with pytest.raises(BackendError):
            RuleBackend().complete("s", "u")
        assert no_network.calls == []


# ---------------------------------------------------------------------------
# MockBackend
# ---------------------------------------------------------------------------


class TestMockBackend:
    def test_returns_responses_in_order(self) -> None:
        mock = MockBackend(["a", "b", "c"])
        assert [mock.complete("s", "u") for _ in range(3)] == ["a", "b", "c"]

    def test_repeats_last_forever(self) -> None:
        mock = MockBackend(["a", "b"])
        results = [mock.complete("s", "u") for _ in range(6)]
        assert results == ["a", "b", "b", "b", "b", "b"]

    def test_single_response_repeats(self) -> None:
        mock = MockBackend(["only"])
        assert [mock.complete("s", "u") for _ in range(4)] == ["only"] * 4

    def test_empty_responses_raise(self) -> None:
        mock = MockBackend([])
        with pytest.raises(BackendError) as excinfo:
            mock.complete("s", "u")
        assert "no responses" in str(excinfo.value)

    def test_calls_counter(self) -> None:
        mock = MockBackend(["a"])
        assert mock.calls == 0
        mock.complete("s", "u")
        mock.complete("s", "u")
        assert mock.calls == 2

    def test_responses_list_is_copied(self) -> None:
        source = ["a", "b"]
        mock = MockBackend(source)
        source.append("c")
        source[0] = "mutated"
        assert mock.complete("s", "u") == "a"
        assert [mock.complete("s", "u") for _ in range(3)] == ["b", "b", "b"]

    def test_instances_are_independent(self) -> None:
        first = MockBackend(["a", "b"])
        second = MockBackend(["a", "b"])
        first.complete("s", "u")
        assert second.complete("s", "u") == "a"


# ---------------------------------------------------------------------------
# OllamaBackend
# ---------------------------------------------------------------------------


class TestOllamaBackend:
    def test_default_name_and_model(self) -> None:
        backend = OllamaBackend()
        assert backend.model == "llama3.2"
        assert backend.name == "ollama:llama3.2"
        assert backend.seed == 0

    def test_custom_model_and_seed(self) -> None:
        backend = OllamaBackend(model="phi3", seed=42)
        assert backend.model == "phi3"
        assert backend.name == "ollama:phi3"
        assert backend.seed == 42

    def test_complete_returns_content(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake = FakeUrlopen(body=ollama_body("triaged!"))
        monkeypatch.setattr(urllib.request, "urlopen", fake)
        assert OllamaBackend().complete("sys", "usr") == "triaged!"

    def test_complete_sends_expected_payload(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake = FakeUrlopen(body=ollama_body())
        monkeypatch.setattr(urllib.request, "urlopen", fake)
        OllamaBackend(model="phi3", seed=42).complete("sys prompt", "user prompt")

        request, timeout = fake.calls[0]
        assert timeout == 120.0
        assert request.full_url == "http://localhost:11434/api/chat"
        assert request.get_method() == "POST"
        assert request.get_header("Content-type") == "application/json"

        payload = sent_payload(fake)
        assert payload["model"] == "phi3"
        assert payload["stream"] is False
        assert payload["options"] == {"temperature": 0.2, "seed": 42}
        assert payload["messages"] == [
            {"role": "system", "content": "sys prompt"},
            {"role": "user", "content": "user prompt"},
        ]

    def test_seed_zero_still_sent(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake = FakeUrlopen(body=ollama_body())
        monkeypatch.setattr(urllib.request, "urlopen", fake)
        OllamaBackend(seed=0).complete("s", "u")
        assert sent_payload(fake)["options"]["seed"] == 0

    def test_host_trailing_slash_normalised(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake = FakeUrlopen(body=ollama_body())
        monkeypatch.setattr(urllib.request, "urlopen", fake)
        OllamaBackend(host="http://localhost:11434/").complete("s", "u")
        request, _ = fake.calls[0]
        assert request.full_url == "http://localhost:11434/api/chat"

    def test_http_error_raises_backend_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        error = urllib.error.HTTPError(
            "http://localhost:11434/api/chat", 500, "kaboom", None, io.BytesIO(b"model not found")
        )
        monkeypatch.setattr(urllib.request, "urlopen", FakeUrlopen(exc=error))
        with pytest.raises(BackendError) as excinfo:
            OllamaBackend().complete("s", "u")
        message = str(excinfo.value)
        assert "500" in message
        assert "model not found" in message

    def test_connection_error_raises_backend_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        error = urllib.error.URLError(ConnectionRefusedError("connection refused"))
        monkeypatch.setattr(urllib.request, "urlopen", FakeUrlopen(exc=error))
        with pytest.raises(BackendError) as excinfo:
            OllamaBackend().complete("s", "u")
        assert "cannot reach" in str(excinfo.value)

    def test_timeout_raises_backend_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(urllib.request, "urlopen", FakeUrlopen(exc=TimeoutError("timed out")))
        with pytest.raises(BackendError) as excinfo:
            OllamaBackend().complete("s", "u")
        assert "failed" in str(excinfo.value)

    def test_non_json_body_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(urllib.request, "urlopen", FakeUrlopen(body=b"<html>oops</html>"))
        with pytest.raises(BackendError) as excinfo:
            OllamaBackend().complete("s", "u")
        assert "non-JSON" in str(excinfo.value)

    def test_missing_content_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        body = json.dumps({"message": {}}).encode()
        monkeypatch.setattr(urllib.request, "urlopen", FakeUrlopen(body=body))
        with pytest.raises(BackendError) as excinfo:
            OllamaBackend().complete("s", "u")
        assert "message.content" in str(excinfo.value)

    def test_missing_message_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(urllib.request, "urlopen", FakeUrlopen(body=b"{}"))
        with pytest.raises(BackendError):
            OllamaBackend().complete("s", "u")

    def test_non_string_content_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        body = json.dumps({"message": {"content": 5}}).encode()
        monkeypatch.setattr(urllib.request, "urlopen", FakeUrlopen(body=body))
        with pytest.raises(BackendError):
            OllamaBackend().complete("s", "u")

    def test_non_object_json_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(urllib.request, "urlopen", FakeUrlopen(body=b'["a", "b"]'))
        with pytest.raises(BackendError) as excinfo:
            OllamaBackend().complete("s", "u")
        assert "JSON object" in str(excinfo.value)


# ---------------------------------------------------------------------------
# GroqBackend
# ---------------------------------------------------------------------------


class TestGroqBackend:
    def test_default_name_and_model(self) -> None:
        backend = GroqBackend()
        assert backend.model == "llama-3.1-8b-instant"
        assert backend.name == "groq:llama-3.1-8b-instant"

    def test_custom_model_name(self) -> None:
        backend = GroqBackend(model="mixtral-8x7b-32768")
        assert backend.name == "groq:mixtral-8x7b-32768"

    def test_missing_key_raises_without_network(
        self, clean_env: pytest.MonkeyPatch, no_network: FakeUrlopen
    ) -> None:
        with pytest.raises(BackendError) as excinfo:
            GroqBackend().complete("s", "u")
        assert "GROQ_API_KEY" in str(excinfo.value)
        assert no_network.calls == []

    def test_blank_key_raises(
        self, clean_env: pytest.MonkeyPatch, no_network: FakeUrlopen
    ) -> None:
        clean_env.setenv("GROQ_API_KEY", "   ")
        with pytest.raises(BackendError) as excinfo:
            GroqBackend().complete("s", "u")
        assert "GROQ_API_KEY" in str(excinfo.value)
        assert no_network.calls == []

    def test_key_read_at_call_time(self, clean_env: pytest.MonkeyPatch) -> None:
        backend = GroqBackend()  # constructed while the key is unset
        with pytest.raises(BackendError):
            backend.complete("s", "u")
        clean_env.setenv("GROQ_API_KEY", "gsk-test-123")
        fake = FakeUrlopen(body=groq_body("now it works"))
        clean_env.setattr(urllib.request, "urlopen", fake)
        assert backend.complete("s", "u") == "now it works"

    def test_complete_sends_expected_payload_and_headers(
        self, clean_env: pytest.MonkeyPatch
    ) -> None:
        clean_env.setenv("GROQ_API_KEY", "gsk-test-123")
        fake = FakeUrlopen(body=groq_body())
        clean_env.setattr(urllib.request, "urlopen", fake)
        GroqBackend(model="mixtral-8x7b-32768").complete("sys prompt", "user prompt")

        request, timeout = fake.calls[0]
        assert timeout == 120.0
        assert request.full_url == "https://api.groq.com/openai/v1/chat/completions"
        assert request.get_method() == "POST"
        assert request.get_header("Authorization") == "Bearer gsk-test-123"
        assert request.get_header("Content-type") == "application/json"

        payload = sent_payload(fake)
        assert payload["model"] == "mixtral-8x7b-32768"
        assert payload["temperature"] == 0.2
        assert "options" not in payload
        assert payload["messages"] == [
            {"role": "system", "content": "sys prompt"},
            {"role": "user", "content": "user prompt"},
        ]

    def test_http_401_raises_backend_error(self, clean_env: pytest.MonkeyPatch) -> None:
        clean_env.setenv("GROQ_API_KEY", "gsk-bad")
        error = urllib.error.HTTPError(
            "https://api.groq.com/openai/v1/chat/completions",
            401,
            "Unauthorized",
            None,
            io.BytesIO(b'{"error": {"message": "Invalid API Key"}}'),
        )
        clean_env.setattr(urllib.request, "urlopen", FakeUrlopen(exc=error))
        with pytest.raises(BackendError) as excinfo:
            GroqBackend().complete("s", "u")
        message = str(excinfo.value)
        assert "401" in message
        assert "Invalid API Key" in message

    def test_empty_choices_raises(self, clean_env: pytest.MonkeyPatch) -> None:
        clean_env.setenv("GROQ_API_KEY", "gsk-test")
        body = json.dumps({"choices": []}).encode()
        clean_env.setattr(urllib.request, "urlopen", FakeUrlopen(body=body))
        with pytest.raises(BackendError) as excinfo:
            GroqBackend().complete("s", "u")
        assert "choices" in str(excinfo.value)

    def test_non_string_content_raises(self, clean_env: pytest.MonkeyPatch) -> None:
        clean_env.setenv("GROQ_API_KEY", "gsk-test")
        body = json.dumps({"choices": [{"message": {"content": None}}]}).encode()
        clean_env.setattr(urllib.request, "urlopen", FakeUrlopen(body=body))
        with pytest.raises(BackendError):
            GroqBackend().complete("s", "u")

    def test_connection_error_raises_backend_error(self, clean_env: pytest.MonkeyPatch) -> None:
        clean_env.setenv("GROQ_API_KEY", "gsk-test")
        error = urllib.error.URLError(OSError("no route to host"))
        clean_env.setattr(urllib.request, "urlopen", FakeUrlopen(exc=error))
        with pytest.raises(BackendError) as excinfo:
            GroqBackend().complete("s", "u")
        assert "cannot reach" in str(excinfo.value)


# ---------------------------------------------------------------------------
# choose_backend: spec parsing
# ---------------------------------------------------------------------------


class TestChooseBackendSpecs:
    @pytest.mark.parametrize(
        ("spec", "cls", "name"),
        [
            ("rules", RuleBackend, "rules"),
            ("mock", MockBackend, "mock"),
            ("ollama", OllamaBackend, "ollama:llama3.2"),
            ("ollama:phi3", OllamaBackend, "ollama:phi3"),
            ("groq", GroqBackend, "groq:llama-3.1-8b-instant"),
            ("groq:mixtral-8x7b-32768", GroqBackend, "groq:mixtral-8x7b-32768"),
        ],
    )
    def test_spec_table(
        self,
        clean_env: pytest.MonkeyPatch,
        no_probe: None,
        spec: str,
        cls: type,
        name: str,
    ) -> None:
        backend = choose_backend(spec)
        assert isinstance(backend, cls)
        assert backend.name == name

    def test_ollama_spec_model_extracted(self, clean_env: pytest.MonkeyPatch) -> None:
        backend = choose_backend("ollama:phi3")
        assert isinstance(backend, OllamaBackend)
        assert backend.model == "phi3"

    def test_kind_case_insensitive_model_case_preserved(
        self, clean_env: pytest.MonkeyPatch
    ) -> None:
        backend = choose_backend("OLLAMA:Phi3")
        assert isinstance(backend, OllamaBackend)
        assert backend.model == "Phi3"
        assert choose_backend("RULES").name == "rules"

    def test_spec_whitespace_tolerated(self, clean_env: pytest.MonkeyPatch) -> None:
        assert isinstance(choose_backend("  rules  "), RuleBackend)
        backend = choose_backend(" ollama : phi3 ".replace(" : ", ":"))
        assert isinstance(backend, OllamaBackend)

    def test_ollama_spec_empty_model_uses_default(self, clean_env: pytest.MonkeyPatch) -> None:
        backend = choose_backend("ollama:")
        assert isinstance(backend, OllamaBackend)
        assert backend.model == "llama3.2"

    def test_seed_propagates_to_ollama(self, clean_env: pytest.MonkeyPatch) -> None:
        backend = choose_backend("ollama:phi3", seed=9)
        assert isinstance(backend, OllamaBackend)
        assert backend.seed == 9

    def test_mock_spec_complete_raises(self, clean_env: pytest.MonkeyPatch) -> None:
        backend = choose_backend("mock")
        assert isinstance(backend, MockBackend)
        with pytest.raises(BackendError):
            backend.complete("s", "u")

    def test_unknown_spec_raises(self, clean_env: pytest.MonkeyPatch) -> None:
        with pytest.raises(BackendError) as excinfo:
            choose_backend("banana")
        message = str(excinfo.value)
        assert "banana" in message
        assert "rules" in message

    def test_explicit_spec_skips_env_and_probe(
        self, clean_env: pytest.MonkeyPatch, no_probe: None
    ) -> None:
        clean_env.setenv("FIRSTLINE_BACKEND", "groq")
        clean_env.setenv("GROQ_API_KEY", "gsk-test")
        backend = choose_backend("rules")
        assert isinstance(backend, RuleBackend)


# ---------------------------------------------------------------------------
# choose_backend: autodetection
# ---------------------------------------------------------------------------


class TestChooseBackendAuto:
    def test_env_spec_used(self, clean_env: pytest.MonkeyPatch, no_probe: None) -> None:
        clean_env.setenv("FIRSTLINE_BACKEND", "ollama:phi3")
        backend = choose_backend(None)
        assert isinstance(backend, OllamaBackend)
        assert backend.model == "phi3"

    def test_env_rules_wins_over_groq_key(
        self, clean_env: pytest.MonkeyPatch, no_probe: None
    ) -> None:
        clean_env.setenv("FIRSTLINE_BACKEND", "rules")
        clean_env.setenv("GROQ_API_KEY", "gsk-test")
        assert isinstance(choose_backend(None), RuleBackend)

    def test_env_auto_falls_through_to_groq(
        self, clean_env: pytest.MonkeyPatch, no_probe: None
    ) -> None:
        clean_env.setenv("FIRSTLINE_BACKEND", "auto")
        clean_env.setenv("GROQ_API_KEY", "gsk-test")
        assert isinstance(choose_backend(None), GroqBackend)

    def test_env_auto_case_insensitive(self, clean_env: pytest.MonkeyPatch) -> None:
        clean_env.setenv("FIRSTLINE_BACKEND", " AUTO ")
        clean_env.setattr(backends, "_ollama_reachable", lambda *a, **k: False)
        assert isinstance(choose_backend(None), RuleBackend)

    def test_groq_key_checked_before_probe(
        self, clean_env: pytest.MonkeyPatch, no_probe: None
    ) -> None:
        clean_env.setenv("GROQ_API_KEY", "gsk-test")
        backend = choose_backend(None)
        assert isinstance(backend, GroqBackend)
        assert backend.name == "groq:llama-3.1-8b-instant"

    def test_probe_true_gives_ollama_with_seed(self, clean_env: pytest.MonkeyPatch) -> None:
        clean_env.setattr(backends, "_ollama_reachable", lambda *a, **k: True)
        backend = choose_backend(None, seed=7)
        assert isinstance(backend, OllamaBackend)
        assert backend.name == "ollama:llama3.2"
        assert backend.seed == 7

    def test_probe_false_gives_rules(self, clean_env: pytest.MonkeyPatch) -> None:
        clean_env.setattr(backends, "_ollama_reachable", lambda *a, **k: False)
        assert isinstance(choose_backend(None), RuleBackend)

    def test_empty_env_treated_as_unset(self, clean_env: pytest.MonkeyPatch) -> None:
        clean_env.setenv("FIRSTLINE_BACKEND", "")
        clean_env.setattr(backends, "_ollama_reachable", lambda *a, **k: False)
        assert isinstance(choose_backend(None), RuleBackend)

    def test_blank_groq_key_skipped(self, clean_env: pytest.MonkeyPatch) -> None:
        clean_env.setenv("GROQ_API_KEY", "   ")
        clean_env.setattr(backends, "_ollama_reachable", lambda *a, **k: False)
        assert isinstance(choose_backend(None), RuleBackend)

    def test_explicit_auto_spec_autodetects(self, clean_env: pytest.MonkeyPatch) -> None:
        clean_env.setattr(backends, "_ollama_reachable", lambda *a, **k: False)
        assert isinstance(choose_backend("auto"), RuleBackend)

    def test_empty_spec_string_autodetects(self, clean_env: pytest.MonkeyPatch) -> None:
        clean_env.setattr(backends, "_ollama_reachable", lambda *a, **k: False)
        assert isinstance(choose_backend(""), RuleBackend)

    def test_default_call_is_deterministic_offline(self, clean_env: pytest.MonkeyPatch) -> None:
        clean_env.setattr(backends, "_ollama_reachable", lambda *a, **k: False)
        first = choose_backend()
        second = choose_backend()
        assert isinstance(first, RuleBackend)
        assert isinstance(second, RuleBackend)
        assert first.name == second.name == "rules"


# ---------------------------------------------------------------------------
# _ollama_reachable probe
# ---------------------------------------------------------------------------


class TestOllamaProbe:
    def test_true_on_200_with_tags_url_and_2s_timeout(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake = FakeUrlopen(body=b'{"models": []}', status=200)
        monkeypatch.setattr(urllib.request, "urlopen", fake)
        assert backends._ollama_reachable() is True
        url, timeout = fake.calls[0]
        assert url == "http://localhost:11434/api/tags"
        assert timeout == 2.0

    def test_false_on_connection_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        error = urllib.error.URLError(ConnectionRefusedError("refused"))
        monkeypatch.setattr(urllib.request, "urlopen", FakeUrlopen(exc=error))
        assert backends._ollama_reachable() is False

    def test_false_on_timeout(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(urllib.request, "urlopen", FakeUrlopen(exc=TimeoutError("slow")))
        assert backends._ollama_reachable() is False

    def test_false_on_error_status(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake = FakeUrlopen(body=b"{}", status=500)
        monkeypatch.setattr(urllib.request, "urlopen", fake)
        assert backends._ollama_reachable() is False


# ---------------------------------------------------------------------------
# live Ollama (deselected by default; run with: pytest -m ollama)
# ---------------------------------------------------------------------------


@pytest.mark.ollama
def test_live_ollama_tiny_completion() -> None:
    """Real round-trip against a local Ollama server running llama3.2."""
    backend = OllamaBackend(model="llama3.2", seed=0)
    out = backend.complete(
        "You are a terse assistant. Reply with a single word.",
        "Say hello.",
    )
    assert isinstance(out, str)
    assert out.strip()
