import time
from typing import Dict, Iterator, List, Optional
from google import genai
from google.genai import types
from config import GEMINI_API_KEY, DEFAULT_MODEL, MAX_RETRIES, RETRY_DELAY
from utils import get_logger

logger = get_logger(__name__)


class LLMClient:
    """Gemini API client"""
    
    def __init__(self, model_name=DEFAULT_MODEL, max_retries=MAX_RETRIES, retry_delay=RETRY_DELAY):
        self.model_name = model_name
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.client = genai.Client(api_key=GEMINI_API_KEY)

    def call(self, prompt: str, **kwargs) -> str:
        """Send prompt to Gemini API"""
        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.models.generate_content(
                    contents=prompt, 
                    model=self.model_name, 
                    **kwargs
                )
                if response and response.text:
                    return response.text.strip()
                else:
                    raise Exception("Empty response received")
                
            except Exception as e:
                if attempt == self.max_retries:
                    raise Exception(f"API call failed after {self.max_retries + 1} attempts: {e}")
                
                time.sleep(self.retry_delay * (2 ** attempt))

    def chat_stream(
        self,
        history: List[Dict[str, str]],
        system_instruction: Optional[str] = None,
        temperature: float = 0.7,
    ) -> Iterator[str]:
        """
        Stream a multi-turn chat reply from Gemini.

        Args:
            history: Conversation so far, as [{"role": "user" | "assistant", "content": str}, ...],
                ending with the latest user message.
            system_instruction: Optional system prompt for the assistant.
            temperature: Sampling temperature.

        Yields:
            Text chunks of the reply as they arrive.
        """
        contents = [
            types.Content(
                role="model" if msg["role"] == "assistant" else "user",
                parts=[types.Part(text=msg["content"])],
            )
            for msg in history
        ]
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
        )
        stream = self.client.models.generate_content_stream(
            model=self.model_name, contents=contents, config=config
        )
        for chunk in stream:
            if chunk.text:
                yield chunk.text
