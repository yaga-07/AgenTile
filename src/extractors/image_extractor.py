from typing import List, Dict, Any
from src.core.extractor import BaseExtractor
from src.core.llm_engine import BaseLLMEngine

import logging
# Configure logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

class ImageExtractorAI(BaseExtractor):
    def __init__(self, llm_engine: 'BaseLLMEngine'):
        self.llm_engine = llm_engine

    def extract(self, image_bytes: bytes, prompt: str = None) -> str:
        """
        Extract text from an image file using an AI model.
        :param image_bytes: The bytes of the image file.
        :param prompt: Optional custom prompt for extraction.
        :return: Extracted text as a string.
        """
        try:
            user_prompt = prompt or "Extract all visible text from this document, preserving the layout and structure of any forms, tables, or sections. Clearly label each field and its corresponding value. Ignore decorative elements and focus on meaningful content."
            messages = [
                {
                    "role": "system",
                    "content": "You are an AI model that extracts text from images."
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ]

            if not isinstance(image_bytes, bytes):
                logger.warning(f"Expecting bytes but got {type(image_bytes)}")

            response = self.llm_engine.generate_from_image(image_bytes=[image_bytes], messages=messages)
            logger.info("Text extraction from image completed successfully.")
        except Exception as e:
            logger.error(f"Failed to extract text from image: {e}")
            raise RuntimeError(f"Failed to extract text from image: {e}")

        return response