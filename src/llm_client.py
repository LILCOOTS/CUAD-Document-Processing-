"""
llm_client.py — Lightweight wrapper around LLM APIs (Anthropic/OpenAI).

Provides a generic completion endpoint and a structured output endpoint.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Type, TypeVar

from pydantic import BaseModel

import config

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

class LLMClientError(Exception):
    pass

class LLMClient:
    """Wrapper for invoking LLM APIs with retry logic."""

    def __init__(self) -> None:
        self.provider = config.MODEL_PROVIDER.lower()
        if self.provider == "anthropic":
            import anthropic
            if not config.ANTHROPIC_API_KEY:
                raise ValueError("ANTHROPIC_API_KEY is not set.")
            self.client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
        elif self.provider == "openai":
            import openai
            if not config.OPENAI_API_KEY:
                raise ValueError("OPENAI_API_KEY is not set.")
            
            kwargs = {"api_key": config.OPENAI_API_KEY}
            if config.OPENAI_BASE_URL:
                kwargs["base_url"] = config.OPENAI_BASE_URL
                
            self.client = openai.OpenAI(**kwargs)
        elif self.provider == "groq":
            import groq
            if not config.GROQ_API_KEY:
                raise ValueError("GROQ_API_KEY is not set.")
            self.client = groq.Groq(api_key=config.GROQ_API_KEY)
        else:
            raise ValueError(f"Unsupported MODEL_PROVIDER: {self.provider}")

    def complete(self, prompt: str, system: str = "") -> str:
        """Get a generic text completion with retry logic."""
        return self._with_retry(self._complete, prompt, system)

    def extract_structured(self, prompt: str, schema: Type[T], system: str = "") -> T:
        """Get a structured output conforming to the provided Pydantic schema."""
        return self._with_retry(self._extract_structured, prompt, schema, system)

    # -----------------------------------------------------------------------
    # Internal execution methods
    # -----------------------------------------------------------------------

    def _complete(self, prompt: str, system: str) -> str:
        if self.provider == "anthropic":
            # Using the latest message API
            response = self.client.messages.create(
                model=config.MODEL_NAME,
                max_tokens=config.MAX_TOKENS_SUMMARY,
                temperature=config.TEMPERATURE,
                system=system,
                messages=[{"role": "user", "content": prompt}],
            )
            return response.content[0].text
        else:
            # OpenAI API
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})

            response = self.client.chat.completions.create(
                model=config.MODEL_NAME,
                max_tokens=config.MAX_TOKENS_SUMMARY,
                temperature=config.TEMPERATURE,
                messages=messages,
            )
            return response.choices[0].message.content or ""

    def _extract_structured(self, prompt: str, schema: Type[T], system: str) -> T:
        """Ask the LLM to output JSON matching the schema and parse it."""
        # Append schema requirements to the system prompt
        schema_json = json.dumps(schema.model_json_schema())
        augmented_system = (
            f"{system}\n\n"
            f"You MUST output valid JSON exactly matching this JSON Schema:\n{schema_json}\n"
            "Do not output markdown code blocks. Output raw JSON only."
        )

        if self.provider == "anthropic":
            response = self.client.messages.create(
                model=config.MODEL_NAME,
                max_tokens=config.MAX_TOKENS_EXTRACTION,
                temperature=config.TEMPERATURE,
                system=augmented_system,
                messages=[{"role": "user", "content": prompt}],
            )
            text_out = response.content[0].text
        else:
            messages = [{"role": "system", "content": augmented_system}, {"role": "user", "content": prompt}]
            response = self.client.chat.completions.create(
                model=config.MODEL_NAME,
                max_tokens=config.MAX_TOKENS_EXTRACTION,
                temperature=config.TEMPERATURE,
                messages=messages,
                response_format={"type": "json_object"}
            )
            text_out = response.choices[0].message.content or ""

        # Cleanup markdown if the model hallucinates it
        text_out = text_out.strip()
        if text_out.startswith("```json"):
            text_out = text_out[7:]
        if text_out.startswith("```"):
            text_out = text_out[3:]
        if text_out.endswith("```"):
            text_out = text_out[:-3]
        text_out = text_out.strip()

        try:
            parsed = json.loads(text_out)
            return schema.model_validate(parsed)
        except Exception as e:
            logger.error("Failed to parse JSON output: %s\nOutput was: %s", e, text_out)
            raise LLMClientError(f"Failed to parse JSON: {e}")

    # -----------------------------------------------------------------------
    # Retry wrapper
    # -----------------------------------------------------------------------

    def _with_retry(self, func, *args, **kwargs):
        delay = config.RETRY_BASE_DELAY
        last_exception = None
        for attempt in range(1, config.MAX_LLM_RETRIES + 1):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                last_exception = e
                logger.warning("LLM API call failed (attempt %d/%d): %s", attempt, config.MAX_LLM_RETRIES, e)
                if attempt < config.MAX_LLM_RETRIES:
                    time.sleep(delay)
                    delay *= 2
        raise LLMClientError(f"LLM API call failed after {config.MAX_LLM_RETRIES} attempts. Last error: {last_exception}")
