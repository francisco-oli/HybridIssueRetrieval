"""The one place that calls an LLM: Gemini, through Google's google-genai SDK."""
from functools import cache

from google import genai

MODEL = "gemini-3.5-flash-lite"


@cache
def _client() -> genai.Client:
    # Reads GEMINI_API_KEY from the environment (GOOGLE_API_KEY wins if both are set); raises if neither is.
    return genai.Client()


def complete(instructions: str, text: str) -> str:
    """The model's reply to `text` under `instructions`. HTTP errors raise google.genai.errors.APIError."""
    reply = _client().interactions.create(model=MODEL, system_instruction=instructions, input=text)
    return reply.output_text or ""
