"""
Unit tests for the local Ollama LLM integration.
"""

import json
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError, URLError

import pytest

from src.llm import LocalLLM


@pytest.fixture
def llm():
    """Create a LocalLLM instance for testing."""
    return LocalLLM(
        timeout=30,
        num_predict=100,
        temperature=0.2,
    )


def mock_ollama_response(payload):
    """Create a mocked Ollama HTTP response."""
    response = MagicMock()
    response.__enter__.return_value.read.return_value = (
        json.dumps(payload).encode("utf-8")
    )
    return response


def test_llm_initialization(llm):
    assert llm.timeout == 30
    assert llm.num_predict == 100
    assert llm.temperature == 0.2
    assert llm.last_metrics == {}


def test_rejects_invalid_timeout():
    with pytest.raises(ValueError):
        LocalLLM(timeout=0)


def test_rejects_invalid_num_predict():
    with pytest.raises(ValueError):
        LocalLLM(num_predict=0)


@pytest.mark.parametrize("temperature", [-0.1, 2.1])
def test_rejects_invalid_temperature(temperature):
    with pytest.raises(ValueError):
        LocalLLM(temperature=temperature)


def test_generate_rejects_empty_prompt(llm):
    with pytest.raises(ValueError):
        llm.generate("")


def test_generate_rejects_whitespace_prompt(llm):
    with pytest.raises(ValueError):
        llm.generate("   ")


def test_generate_success(llm):
    payload = {
        "response": "FFT filtering uses frequency-domain processing.",
        "load_duration": 1_000_000_000,
        "prompt_eval_duration": 2_000_000_000,
        "eval_duration": 4_000_000_000,
        "total_duration": 7_000_000_000,
        "eval_count": 20,
    }

    with patch(
        "src.llm.urlopen",
        return_value=mock_ollama_response(payload),
    ) as mock_urlopen:
        result = llm.generate("Explain FFT filtering.")

    assert result == "FFT filtering uses frequency-domain processing."
    mock_urlopen.assert_called_once()

    assert llm.last_metrics["model_load_seconds"] == 1.0
    assert llm.last_metrics["prompt_processing_seconds"] == 2.0
    assert llm.last_metrics["generation_seconds"] == 4.0
    assert llm.last_metrics["total_seconds"] == 7.0
    assert llm.last_metrics["generated_tokens"] == 20
    assert llm.last_metrics["tokens_per_second"] == 5.0


def test_generate_builds_correct_request(llm):
    payload = {
        "response": "Test response",
        "load_duration": 0,
        "prompt_eval_duration": 0,
        "eval_duration": 0,
        "total_duration": 0,
        "eval_count": 0,
    }

    with patch(
        "src.llm.urlopen",
        return_value=mock_ollama_response(payload),
    ) as mock_urlopen:
        llm.generate("Test prompt")

    request = mock_urlopen.call_args.args[0]

    assert request.full_url.endswith("/api/generate")
    assert request.get_method() == "POST"

    request_payload = json.loads(request.data.decode("utf-8"))

    assert request_payload["model"] == llm.model
    assert request_payload["prompt"] == "Test prompt"
    assert request_payload["stream"] is False
    assert request_payload["options"]["num_predict"] == 100
    assert request_payload["options"]["temperature"] == 0.2


def test_generate_handles_http_error(llm):
    error = HTTPError(
        url="http://localhost:11434/api/generate",
        code=500,
        msg="Internal Server Error",
        hdrs=None,
        fp=None,
    )

    with patch("src.llm.urlopen", side_effect=error):
        with pytest.raises(RuntimeError, match="HTTP error 500"):
            llm.generate("Test prompt")


def test_generate_handles_connection_error(llm):
    with patch(
        "src.llm.urlopen",
        side_effect=URLError("Connection refused"),
    ):
        with pytest.raises(RuntimeError, match="Could not connect"):
            llm.generate("Test prompt")


def test_generate_handles_timeout(llm):
    with patch(
        "src.llm.urlopen",
        side_effect=TimeoutError("Request timed out"),
    ):
        with pytest.raises(RuntimeError, match="Could not connect"):
            llm.generate("Test prompt")


def test_generate_handles_invalid_json(llm):
    response = MagicMock()
    response.__enter__.return_value.read.return_value = b"not valid json"

    with patch("src.llm.urlopen", return_value=response):
        with pytest.raises(RuntimeError, match="invalid JSON"):
            llm.generate("Test prompt")


def test_generate_handles_empty_response(llm):
    payload = {"response": "   "}

    with patch(
        "src.llm.urlopen",
        return_value=mock_ollama_response(payload),
    ):
        with pytest.raises(RuntimeError, match="empty response"):
            llm.generate("Test prompt")


def test_generate_handles_missing_response_field(llm):
    payload = {"model": "llama3.2:1b"}

    with patch(
        "src.llm.urlopen",
        return_value=mock_ollama_response(payload),
    ):
        with pytest.raises(RuntimeError, match="empty response"):
            llm.generate("Test prompt")


def test_generate_handles_zero_generation_duration(llm):
    payload = {
        "response": "Test response",
        "load_duration": 0,
        "prompt_eval_duration": 0,
        "eval_duration": 0,
        "total_duration": 0,
        "eval_count": 10,
    }

    with patch(
        "src.llm.urlopen",
        return_value=mock_ollama_response(payload),
    ):
        result = llm.generate("Test prompt")

    assert result == "Test response"
    assert llm.last_metrics["tokens_per_second"] == 0.0