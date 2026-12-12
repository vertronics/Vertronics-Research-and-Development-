
"""
Local LLM integration for the hybrid RAG application.

Uses the Ollama HTTP API to generate responses locally.
No cloud LLM service is required for text generation.

Features:
- Configurable output token limit.
- Controlled generation temperature.
- Request timeout handling.
- Ollama performance metrics.
"""

import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from config import OLLAMA_BASE_URL, OLLAMA_MODEL


class LocalLLM:
    """Generate text using a locally hosted Ollama model."""

    def __init__(
        self,
        timeout: int = 180,
        num_predict: int = 220,
        temperature: float = 0.2,
    ):
        self.base_url = OLLAMA_BASE_URL.rstrip("/")
        self.model = OLLAMA_MODEL
        self.timeout = timeout
        self.num_predict = num_predict
        self.temperature = temperature

        self.last_metrics = {}

        if timeout <= 0:
            raise ValueError("Timeout must be positive.")

        if num_predict <= 0:
            raise ValueError("num_predict must be positive.")

        if not 0.0 <= temperature <= 2.0:
            raise ValueError("Temperature must be between 0 and 2.")

    def generate(self, prompt: str) -> str:
        """
        Generate a response from the local Ollama model.

        Args:
            prompt: Complete prompt sent to the model.

        Returns:
            Generated response as a string.

        Raises:
            ValueError: If the prompt is empty.
            RuntimeError: If Ollama cannot generate a response.
        """

        if not prompt or not prompt.strip():
            raise ValueError("Prompt must not be empty.")

        url = f"{self.base_url}/api/generate"

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_predict": self.num_predict,
                "temperature": self.temperature,
            },
        }

        request = Request(
            url=url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urlopen(request, timeout=self.timeout) as response:
                result = json.loads(
                    response.read().decode("utf-8")
                )

        except HTTPError as error:
            raise RuntimeError(
                f"Ollama returned HTTP error {error.code}."
            ) from error

        except (URLError, TimeoutError) as error:
            raise RuntimeError(
                "Could not connect to Ollama. "
                "Check that Ollama is running."
            ) from error

        except json.JSONDecodeError as error:
            raise RuntimeError(
                "Ollama returned an invalid JSON response."
            ) from error

        generated_text = result.get("response", "")

        if not generated_text or not generated_text.strip():
            raise RuntimeError(
                "Ollama returned an empty response."
            )

        # Capture performance metrics returned by Ollama.
        load_duration = result.get("load_duration", 0)
        prompt_duration = result.get("prompt_eval_duration", 0)
        generation_duration = result.get("eval_duration", 0)
        total_duration = result.get("total_duration", 0)

        generated_tokens = result.get("eval_count", 0)

        generation_seconds = generation_duration / 1e9

        tokens_per_second = (
            generated_tokens / generation_seconds
            if generation_seconds > 0
            else 0.0
        )

        self.last_metrics = {
            "model_load_seconds": round(load_duration / 1e9, 3),
            "prompt_processing_seconds": round(prompt_duration / 1e9, 3),
            "generation_seconds": round(generation_seconds, 3),
            "total_seconds": round(total_duration / 1e9, 3),
            "generated_tokens": generated_tokens,
            "tokens_per_second": round(tokens_per_second, 2),
        }

        print("\nOLLAMA GENERATION METRICS")
        print("-" * 35)

        for metric, value in self.last_metrics.items():
            print(f"{metric}: {value}")

        print("-" * 35)

        return generated_text.strip()
