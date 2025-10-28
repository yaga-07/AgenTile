import logging
import os
import time
from dotenv import load_dotenv
from typing import Optional, List, Dict, Any, Union

import magic
import vertexai
from google import genai
from google.genai import types
from google.cloud import aiplatform
from google.oauth2 import service_account
from vertexai.generative_models import GenerativeModel, Part

from src.core.llm_engine import BaseLLMEngine

load_dotenv()


mime = magic.Magic(mime=True)

# Configure logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

class GoogleLLMEngine(BaseLLMEngine):
    def __init__(self, model: str, api_key: Optional[str] = None):
        try:
            self.model = model
            self.api_key = api_key
            self.client = None
            self.credentials = None
            self.client_type = None
            self.logger = logger  # Use the module logger

            project_id = os.environ.get("GOOGLE_PROJECT_ID")
            location = os.environ.get("GOOGLE_LOCATION")
            credentials_path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
            # Model pricing attributes for Gemini models (per 1M tokens, USD)
            self.MODEL_PRICING = {
                "gemini-2.5-pro": {
                    "input_token_price_low": 1.25,
                    "input_token_price_high": 2.50,
                    "output_token_price_low": 10.00,
                    "output_token_price_high": 15.00,
                    "cache_token_price_low": 0.31,
                    "cache_token_price_high": 0.625,
                    "storage_price_per_million_per_hour": 4.50,
                },
                "gemini-2.5-flash": {
                    "input_token_price_low": 0.30,
                    "input_token_price_high": 0.30,
                    "output_token_price_low": 2.50,
                    "output_token_price_high": 2.50,
                    "cache_token_price_low": 0.075,
                    "cache_token_price_high": 0.075,
                    "storage_price_per_million_per_hour": 1.00,
                },
            }

            # If API key is provided, try to initialize genai client directly
            if self.api_key or os.environ.get("GEMINI_API_KEY", ""):
                api_key = self.api_key or os.environ.get("GEMINI_API_KEY", "")
                try:
                    self.client = genai.Client(api_key=api_key)
                    self.client_type = "genai"
                    self.logger.info("Successfully initialized direct genai client using API key.")
                except Exception as e:
                    self.logger.error(f"Failed to initialize genai client with API key: {e}")
                    self.client = None
                    self.client_type = None
            # Only try Vertex AI if all three env vars are present
            elif project_id and location and credentials_path:
                try:
                    if not self.credentials:
                        SCOPES = ['https://www.googleapis.com/auth/cloud-platform']
                        self.credentials = service_account.Credentials.from_service_account_file(credentials_path, scopes=SCOPES)
                        self.logger.info("Loaded service account credentials from file (fallback).")
                    vertexai.init(
                        project=project_id,
                        location=location,
                        credentials=self.credentials
                    )
                    self.logger.info("Initializing genai SDK with Vertex AI as fallback.")
                    self.client = genai.Client(
                        vertexai=True,
                        credentials=self.credentials,
                        project=project_id,
                        location=location,
                    )
                    
                    self.client_type = "genai"
                    self.logger.info(f"Successfully initialized direct genai client using model {self.model}")
                except Exception as e:
                    self.logger.warning(f"Direct GenAI initialization with Vertex AI failed: {e}. No client initialized.")
                    self.client = None
                    self.client_type = None
                
            else:
                self.logger.warning("Insufficient credentials for Vertex AI (need GOOGLE_PROJECT_ID, GOOGLE_LOCATION, and GOOGLE_APPLICATION_CREDENTIALS). Skipping Vertex AI initialization.")

            # As a fallback, try to initialize genai client with Vertex AI if not already set and all creds are present
            if self.client is None and project_id and location and credentials_path:
                try:
                    self.credentials = service_account.Credentials.from_service_account_file(credentials_path)
                    self.logger.info("Loaded service account credentials from file.")
                    aiplatform.init(project=project_id, location=location, credentials=self.credentials)
                    self.client = GenerativeModel(model_name=self.model)
                    self.client_type = "vertexai"
                    self.logger.info(f"Successfully initialized Gemini client via Vertex AI using model {self.model}")
                except Exception as e:
                    self.logger.error(f"Error initializing Gemini client: {e}")
                    self.logger.error("\nPlease verify:")
                    self.logger.error(f"1. Project ID is correct: {project_id}")
                    self.logger.error("2. You have necessary IAM permissions")
                    self.logger.error("3. Vertex AI API is enabled in your project")
                    self.logger.error("4. GOOGLE_APPLICATION_CREDENTIALS is properly set")
                    self.client = None
                    self.client_type = None

        except Exception as e:
            logger.error(f"Failed to initialize Google LLM Engine: {e}")
            raise
        
    
    def calculate_token_costs_with_explicit_cache(
        self,
        total_input_tokens,
        total_output_tokens,
        page_count=1,
        cached_tokens=0,
        cached_ttl_secs=1800,  # 30 minutes
        input_token_threshold=200_000,
        output_token_threshold=200_000,
        cache_token_threshold=200_000,
    ):
        """
        Calculate total and per-page cost based on token usage and pricing for a given model.
        All prices are expected per 1 million tokens.
        """
        pricing = self.MODEL_PRICING.get(self.model, None)

        if not pricing:
            raise ValueError(f"No pricing found for model: {self.model}")

        input_token_price = pricing["input_token_price_low"] if total_input_tokens <= input_token_threshold else pricing["input_token_price_high"]
        output_token_price = pricing["output_token_price_low"] if total_output_tokens <= output_token_threshold else pricing["output_token_price_high"]
        cache_token_price = pricing["cache_token_price_low"] if cached_tokens <= cache_token_threshold else pricing["cache_token_price_high"]

        per_token_input_cost = input_token_price / 1_000_000
        per_token_output_cost = output_token_price / 1_000_000
        per_token_cache_cost = cache_token_price / 1_000_000

        input_cost = total_input_tokens * per_token_input_cost
        output_cost = total_output_tokens * per_token_output_cost
        caching_cost = cached_tokens * per_token_cache_cost

        ttl_hours = cached_ttl_secs / 3600
        storage_cost = (cached_tokens / 1_000_000) * pricing["storage_price_per_million_per_hour"] * ttl_hours

        total_cost = input_cost + output_cost + caching_cost + storage_cost
        cost_per_page = total_cost / page_count if page_count else 0.0

        return total_cost, cost_per_page

    def calculate_token_costs(
        self,
        total_input_tokens,
        total_output_tokens,
        page_count=1,
        cached_tokens=0,
        input_token_threshold=200_000,
        output_token_threshold=200_000,
    ):
        """
        Calculate total and per-page cost based on token usage and pricing for Gemini 2.5 Pro with implicit caching.
        cached_tokens (implicit) are billed at 0.25x the standard input price, with no storage cost.
        """
        pricing = self.MODEL_PRICING.get(self.model, None)

        if not pricing:
            raise ValueError(f"No pricing found for model: {self.model}")

        # 1. Determine the correct tier pricing for standard input and output
        # NOTE: total_input_tokens here should be the 'uncached' tokens
        input_token_price = pricing["input_token_price_low"] if total_input_tokens <= input_token_threshold else pricing["input_token_price_high"]
        output_token_price = pricing["output_token_price_low"] if total_output_tokens <= output_token_threshold else pricing["output_token_price_high"]
        
        # 2. Calculate the Implicit Cache Token Price (Discounted Input Price)
        # Assuming the discount is 75% (or 0.25x the input price) for the cached tokens
        IMPLICIT_CACHE_RATE = 0.25
        implicit_cache_token_price = input_token_price * IMPLICIT_CACHE_RATE

        # Convert to cost per token
        per_token_input_cost = input_token_price / 1_000_000
        per_token_output_cost = output_token_price / 1_000_000
        per_token_cache_cost = implicit_cache_token_price / 1_000_000

        # Calculate costs
        input_cost = total_input_tokens * per_token_input_cost
        output_cost = total_output_tokens * per_token_output_cost
        
        # This is the cost for the cached tokens at the discounted rate
        caching_cost = cached_tokens * per_token_cache_cost
        
        # 3. Eliminate Storage Cost (This is the critical change for implicit caching)
        storage_cost = 0.0  # Implicit caching has no storage cost (TTL is short and managed by Google)
        
        total_cost = input_cost + output_cost + caching_cost + storage_cost
        cost_per_page = total_cost / page_count if page_count else 0.0

        return total_cost, cost_per_page

    def _retry_with_backoff(self, func, *args, max_retries=5, initial_delay=2, backoff_factor=2, **kwargs):
        """
        Retry a function with exponential backoff on 429/resource exhausted errors.
        """
        delay = initial_delay
        for attempt in range(max_retries):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                # Check for Google GenAI/VertexAI 429 error
                if hasattr(e, 'code') and getattr(e, 'code', None) == 429:
                    self.logger.warning(f"Rate limit hit (429). Attempt {attempt+1}/{max_retries}. Retrying in {delay}s...")
                elif 'RESOURCE_EXHAUSTED' in str(e) or '429' in str(e):
                    self.logger.warning(f"Resource exhausted (429). Attempt {attempt+1}/{max_retries}. Retrying in {delay}s...")
                else:
                    raise
                time.sleep(delay)
                delay *= backoff_factor
        self.logger.error(f"Max retries reached for function {func.__name__}. Raising last error.")
        raise

    def _count_tokens(self, prompt: str = None, response: str = None, media_parts=None):
        """
        Count tokens for input and output using the client if available.
        If media_parts is provided, include them in the input for token counting.
        Returns a dict with input_tokens and output_tokens (if response provided).
        """
        input_tokens = None
        output_tokens = None
        try:
            if self.client_type == "genai":
                contents = []
                if prompt:
                    contents.append(prompt)
                if media_parts:
                    contents.extend(media_parts)
                in_token_counts = self.client.models.count_tokens(model=self.model, contents=contents)
                input_tokens = in_token_counts.total_tokens if hasattr(in_token_counts, 'total_tokens') else in_token_counts
                if response is not None:
                    out_token_counts = self.client.models.count_tokens(model=self.model, contents=[response])
                    output_tokens = out_token_counts.total_tokens if hasattr(out_token_counts, 'total_tokens') else out_token_counts
        except Exception as e:
            self.logger.warning(f"Token counting failed: {e}")
        return {"input_tokens": input_tokens, "output_tokens": output_tokens}

    def _extract_token_counts_from_response(self, response):
        """
        Extract token counts from the response's usage_metadata if available.
        Returns a dict with input_tokens, cached_tokens, output_tokens.
        input_tokens = prompt_token_count - cached_content_token_count
        cached_tokens = cached_content_token_count
        output_tokens = candidates_token_count
        """
        input_tokens = None
        cached_tokens = None
        output_tokens = None
        try:
            usage = getattr(response, "usage_metadata", None)
            if usage:
                prompt_token_count = getattr(usage, "prompt_token_count", None)
                cached_content_token_count = getattr(usage, "cached_content_token_count", 0) or 0
                candidates_token_count = getattr(usage, "candidates_token_count", None)
                input_tokens = (prompt_token_count or 0) - (cached_content_token_count or 0)
                cached_tokens = cached_content_token_count
                output_tokens = candidates_token_count
        except Exception as e:
            self.logger.warning(f"Failed to extract token counts from response: {e}")
        return {"input_tokens": input_tokens, "cached_tokens": cached_tokens, "output_tokens": output_tokens}

    def generate(self, messages: List[Dict[Any, Any]], count_token: bool = False, tools: List[Dict[str, Any]] | None = None, **kwargs) -> str | Dict[str, Any]:
        """
        Generate a response from the model based on the given prompt.
        Optionally count tokens for input and output.
        :param messages: The input prompt for the model.
        :param count_token: Whether to count tokens for input and output.
        :param kwargs: Additional arguments for the model.
        :return: The generated response as a string or dict with tokens if count_token=True.
        """
        def _call():
            if self.client_type == "vertexai":
                prompt = "\n".join([msg.get("content", "") for msg in messages])
                response = self.client.generate_content(prompt, **kwargs)
                text = response.text if hasattr(response, "text") else str(response)
                return response, text
            elif self.client_type == "genai":
                from google.genai.types import Tool, GenerateContentConfig
                prompt = "\n".join([msg.get("content", "") for msg in messages])
                config = None
                if tools:
                    # Single Tool wrapper with multiple function declarations as recommended
                    tool = Tool(function_declarations=tools)
                    config = GenerateContentConfig(tools=[tool], **kwargs)
                response = (
                    self.client.models.generate_content(
                        model=self.model,
                        contents=[prompt],
                        config=config,
                        **({} if config else kwargs)
                    )
                )
                text = response.text if hasattr(response, "text") else str(response)
                return response, text
            else:
                raise RuntimeError("Client not initialized properly.")
        response, text = self._retry_with_backoff(_call)
        # If tools were provided, attempt to extract function call
        if tools and self.client_type == "genai":
            try:
                # google.genai responses may have candidates[0].content.parts[*].function_call
                candidates = getattr(response, "candidates", []) or []
                for c in candidates:
                    content = getattr(c, "content", None)
                    parts = getattr(content, "parts", []) if content else []
                    for p in parts:
                        fc = getattr(p, "function_call", None)
                        if fc and getattr(fc, "name", None) is not None:
                            args = getattr(fc, "args", {}) or {}
                            return {"tool_call": {"name": fc.name, "arguments": dict(args)}}
            except Exception:
                pass
        if count_token:
            tokens = self._extract_token_counts_from_response(response)
            return {"response": text, **tokens}
        return text

    def generate_from_image(self, image_bytes: List[bytes], messages: List[Dict[Any, Any]], count_token: bool = False, tools: List[Dict[str, Any]] | None = None, **kwargs) -> str | Dict[str, Any]:
        """
        Generate a response from the model based on the content of an image.
        Optionally count tokens for input and output.
        :param image_bytes: The bytes of the image file.
        :param messages: The input prompt for the model.
        :param count_token: Whether to count tokens for input and output.
        :param kwargs: Additional arguments for the model.
        :return: The generated response as a string or dict with tokens if count_token=True.
        """
        def _call():
            contents = []
            for msg in messages:
                if isinstance(msg, dict) and "content" in msg:
                    contents.append(msg["content"])
            image_parts = []
            if self.client_type == "vertexai":
                from vertexai.generative_models import Part
                image_parts = [
                    Part.from_data(image, mime_type=mime.from_buffer(image))
                    for image in image_bytes
                    if isinstance(image, bytes)
                ]
                contents.extend(image_parts)
                response = self.client.generate_content(contents=contents, **kwargs)
                text = response.text if hasattr(response, "text") else str(response)
                return response, text
            elif self.client_type == "genai":
                from google.genai.types import Part, Tool, GenerateContentConfig
                image_parts = [
                    Part.from_bytes(data=image, mime_type=mime.from_buffer(image))
                    for image in image_bytes
                    if isinstance(image, bytes)
                ]
                contents.extend(image_parts)
                config = None
                if tools:
                    tool = Tool(function_declarations=tools)
                    config = GenerateContentConfig(tools=[tool], **kwargs)
                response = self.client.models.generate_content(model=self.model, contents=contents, config=config, **({} if config else kwargs))
                text = response.text if hasattr(response, "text") else str(response)
                return response, text
            else:
                raise RuntimeError("Client not initialized properly.")
        response, text = self._retry_with_backoff(_call)
        if tools and self.client_type == "genai":
            try:
                candidates = getattr(response, "candidates", []) or []
                for c in candidates:
                    content = getattr(c, "content", None)
                    parts = getattr(content, "parts", []) if content else []
                    for p in parts:
                        fc = getattr(p, "function_call", None)
                        if fc and getattr(fc, "name", None) is not None:
                            args = getattr(fc, "args", {}) or {}
                            return {"tool_call": {"name": fc.name, "arguments": dict(args)}}
            except Exception:
                pass
        if count_token and self.client_type == "genai":
            tokens = self._extract_token_counts_from_response(response)
            return {"response": text, **tokens}
        return text

    def generate_from_pdf(self, pdf_bytes: List[bytes], messages: List[Dict[Any, Any]], count_token: bool = False, tools: List[Dict[str, Any]] | None = None, **kwargs) -> str | Dict[str, Any]:
        """
        Generate a response from the model based on the content of a PDF file.
        Optionally count tokens for input and output.
        :param pdf_bytes: The bytes of the PDF file.
        :param messages: The input prompt for the model.
        :param count_token: Whether to count tokens for input and output.
        :param kwargs: Additional arguments for the model.
        :return: The generated response as a string or dict with tokens if count_token=True.
        """
        def _call():
            contents = []
            for msg in messages:
                if isinstance(msg, dict) and "content" in msg:
                    contents.append(msg["content"])
            pdf_parts = []
            if self.client_type == "vertexai":
                from vertexai.generative_models import Part
                pdf_parts = [Part.from_data(pdf, mime_type="application/pdf") for pdf in pdf_bytes]
                contents.extend(pdf_parts)
                response = self.client.generate_content(contents=contents, **kwargs)
                text = response.text if hasattr(response, "text") else str(response)
                return response, text
            elif self.client_type == "genai":
                from google.genai.types import Part, Tool, GenerateContentConfig
                pdf_parts = [Part.from_bytes(data=pdf, mime_type="application/pdf") for pdf in pdf_bytes]
                contents.extend(pdf_parts)
                config = None
                if tools:
                    tool = Tool(function_declarations=tools)
                    config = GenerateContentConfig(tools=[tool], **kwargs)
                response = self.client.models.generate_content(model=self.model, contents=contents, config=config, **({} if config else kwargs))
                text = response.text if hasattr(response, "text") else str(response)
                return response, text
            else:
                raise RuntimeError("Client not initialized properly.")
        response, text = self._retry_with_backoff(_call)
        if tools and self.client_type == "genai":
            try:
                candidates = getattr(response, "candidates", []) or []
                for c in candidates:
                    content = getattr(c, "content", None)
                    parts = getattr(content, "parts", []) if content else []
                    for p in parts:
                        fc = getattr(p, "function_call", None)
                        if fc and getattr(fc, "name", None) is not None:
                            args = getattr(fc, "args", {}) or {}
                            return {"tool_call": {"name": fc.name, "arguments": dict(args)}}
            except Exception:
                pass
        if count_token and self.client_type == "genai":
            tokens = self._extract_token_counts_from_response(response)
            return {"response": text, **tokens}
        return text

    def generate_from_media(self, media_bytes: List[bytes] | types.CachedContent, messages: List[Dict[Any, Any]], reason: bool = False, count_token: bool = False, tools: List[Dict[str, Any]] | None = None, **kwargs) -> str | Dict[str, Any]:
        """
        Generate a response from the model based on a mix of media files (images, pdfs, txt).
        Optionally count tokens for input and output.
        :param media_bytes: List of bytes objects (images, pdfs, txt files).
        :param messages: List of dicts with 'content' keys for prompts.
        :param count_token: Whether to count tokens for input and output.
        :param kwargs: Additional arguments for the model.
        :return: The generated response as a string or dict with tokens if count_token=True.
        """
        def _call():
            from google.genai import types
            contents = [msg["content"] for msg in messages if isinstance(msg, dict) and "content" in msg]
            all_parts = list(contents)  # initially add text content only

            is_cached_content = isinstance(media_bytes, types.CachedContent)

            if not is_cached_content:
                parts = []
                allowed_mime_prefixes = ["image/jpeg", "image/png", "application/pdf", "text/plain"]

                for media in media_bytes:
                    if not isinstance(media, bytes):
                        self.logger.warning(f"Media is not bytes: {type(media)}. Skipping this file.")
                        continue

                    mime_type = mime.from_buffer(media)
                    if any(mime_type.startswith(prefix) for prefix in allowed_mime_prefixes):
                        if self.client_type == "vertexai":
                            from vertexai.generative_models import Part as VertexPart
                            parts.append(VertexPart.from_data(media, mime_type=mime_type))
                        elif self.client_type == "genai":
                            from google.genai.types import Part as GenaiPart
                            parts.append(GenaiPart.from_bytes(data=media, mime_type=mime_type))
                    else:
                        self.logger.warning(f"Unsupported mime type for media: {mime_type}. Skipping this file.")

                all_parts.extend(parts)

            if self.client_type == "vertexai":
                from vertexai.generative_models import GenerationConfig as VertexGenerationConfig
                generation_config = VertexGenerationConfig(**kwargs)
                response = self.client.generate_content(contents=all_parts, generation_config=generation_config)

            elif self.client_type == "genai":
                from google.genai import types
                from google.genai.types import GenerateContentConfig as GenaiGenerationConfig, Tool

                if reason:
                    generation_config = GenaiGenerationConfig(
                        **kwargs,
                        thinking_config=types.ThinkingConfig(thinking_budget=-1)
                    )
                else:
                    generation_config = GenaiGenerationConfig(**kwargs)

                if tools:
                    tool = Tool(function_declarations=tools)
                    # GenaiGenerationConfig is an alias of GenerateContentConfig; set tools directly
                    generation_config.tools = [tool]

                if is_cached_content:
                    generation_config.cached_content = media_bytes.name
                    response = self.client.models.generate_content(model=self.model, contents=contents, config=generation_config)
                else:
                    response = self.client.models.generate_content(model=self.model, contents=all_parts, config=generation_config)

            else:
                raise RuntimeError("Client not initialized properly.")

            text = response.text if hasattr(response, "text") else str(response)
            return response, text

        response, text = self._retry_with_backoff(_call)
        if tools and self.client_type == "genai":
            try:
                candidates = getattr(response, "candidates", []) or []
                for c in candidates:
                    content = getattr(c, "content", None)
                    parts = getattr(content, "parts", []) if content else []
                    for p in parts:
                        fc = getattr(p, "function_call", None)
                        if fc and getattr(fc, "name", None) is not None:
                            args = getattr(fc, "args", {}) or {}
                            return {"tool_call": {"name": fc.name, "arguments": dict(args)}}
            except Exception:
                pass
        if count_token and self.client_type == "genai":
            tokens = self._extract_token_counts_from_response(response)
            return {"response": text, **tokens}
        return text
    
    def create_cache(self, contents: List[Union[str,Any]], ttl: str = "100s", display_name: str = "media_cache") -> types.CachedContent:
        """
        Create a cache with the given contents.
        :param contents: List of Part objects to cache.
        :param ttl: Time to live for the cache.
        :param display_name: Display name for the cache.
        :return: The created cache object.
        """
        if self.client_type == "genai":
            from google.genai.types import CreateCachedContentConfig, Part
            from google.genai import errors
            try:
                part_contents = []
                for content in contents:
                    if isinstance(content, str):
                        part_contents.append(Part.from_text(text=content))
                    elif isinstance(content, bytes):
                        if mime.from_buffer(content).startswith("image/") or mime.from_buffer(content) == "application/pdf":
                            part_contents.append(Part.from_bytes(data=content, mime_type=mime.from_buffer(content)))
                    elif isinstance(content, Part):
                        part_contents.append(content)
                    else:
                        raise ValueError(f"Unsupported content type: {type(content)}. Must be str, bytes, or Part.")
                config = CreateCachedContentConfig(ttl=ttl, display_name=display_name, contents=part_contents)
                cache = self.client.caches.create(model=self.model, config=config)
                self.logger.debug(f"Cache created with ID: {cache.name}")
                return cache
            except errors.ClientError as e:
                # Catch specific error for too small cached content and return None
                error_message = getattr(e, 'message', str(e))
                if (
                    hasattr(e, 'code') and e.code == 400 and
                    'Cached content is too small' in error_message
                ):
                    self.logger.warning(f"Cache creation failed: {error_message}")
                    return None
                raise
        else:
            raise RuntimeError("Cache creation is only supported with genai client.")

    def __repr__(self):
        return f"GoogleLLM(model_name={self.model}, mode={self.client_type})"