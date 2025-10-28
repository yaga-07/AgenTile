from typing import List, Dict, Any
from src.core.extractor import BaseExtractor
from src.core.llm_engine import BaseLLMEngine

import logging
from PyPDF2 import PdfReader, PdfWriter
from io import BytesIO

# Configure logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

def _split_pdf_pages(pdf_bytes):
    reader = PdfReader(BytesIO(pdf_bytes))
    pages = []
    for page_num in range(len(reader.pages)):
        writer = PdfWriter()
        writer.add_page(reader.pages[page_num])
        output = BytesIO()
        writer.write(output)
        pages.append(output.getvalue())
    return pages

class PDFExtractor(BaseExtractor):
    def extract(self, file_path: str) -> str:
        # Implement PDF extraction logic here
        return "PDF text"

class PDFExtractionAI(BaseExtractor):
    def __init__(self, llm_engine: 'BaseLLMEngine'):
        self.llm_engine = llm_engine
        
    def extract(self, pdf_bytes: bytes, page_wise: bool = False, prompt: str = None) -> str | List[str]:
        """
        Extract text from a PDF file using an AI model.
        :param pdf_bytes: The bytes of the PDF file.
        :param page_wise: If True, extract text page by page.
        :param prompt: Optional custom prompt for extraction.
        :return: Extracted text as a string or list of strings (if page_wise).
        """
        try:
            user_prompt = prompt or "Extract all visible text from this document, preserving the layout and structure of any forms, tables, or sections. Clearly label each field and its corresponding value. Ignore decorative elements and focus on meaningful content."
            messages = [
                {
                    "role": "system",
                    "content": "You are an AI model that extracts text from PDF files."
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ]
            if page_wise:
                page_bytes_list = _split_pdf_pages(pdf_bytes)
                responses = []
                for page_bytes in page_bytes_list:
                    response = self.llm_engine.generate_from_pdf(pdf_bytes=[page_bytes], messages=messages)
                    responses.append(response)
                logger.info("Page-wise text extraction from PDF completed successfully.")
                return responses
            else:
                response = self.llm_engine.generate_from_pdf(pdf_bytes=[pdf_bytes], messages=messages)
                logger.info("Text extraction from PDF completed successfully.")
                return response
        except Exception as e:
            logger.error(f"Failed to extract text from PDF: {e}")
            raise RuntimeError(f"Failed to extract text from PDF: {e}")

