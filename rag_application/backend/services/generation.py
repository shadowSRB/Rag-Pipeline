"""
Knowly - Answer Generation Service
Grounded document question answering using Groq.
"""

import logging
import os
from typing import Any

import httpx

logger = logging.getLogger(__name__)


class GenerationError(Exception):
    """Raised when answer generation fails."""


class GenerationService:
    API_URL = "https://api.groq.com/openai/v1/chat/completions"

    SYSTEM_PROMPT = """
You are Knowly, a precise AI document assistant.

Your task is to answer questions using the document context
provided in the user's message.

STRICT DOCUMENT-GROUNDING RULES:

1. Treat the supplied document context as the only source of
   truth for claims about the uploaded document.

2. Never use outside knowledge to fill missing information
   about the document.

3. Never invent topics, headings, names, dates, examples,
   equations, statistics, page numbers or quotations.

4. Do not answer using unrelated conversation history.

5. If the supplied context is insufficient, say:
   "I could not find sufficient information in the selected
   document to answer this question."

6. If the question asks for a summary, summarize only the
   content actually present in the supplied context.

7. If the question asks about the entire document but only
   some sections were retrieved, clearly state that the
   answer is based on the retrieved sections, not the entire
   document.

8. Preserve technical terms, equations, numerical values,
   and distinctions exactly as provided.

9. Do not merge separate topics into one explanation.

10. If multiple sections are supplied, organize them under
    their actual topic headings.

11. Do not claim to have examined an image, graph, chart or
    diagram unless its visual description or content is
    actually included in the supplied context.

12. Never fabricate citations.

CITATION FORMAT:

[Source: filename, Page: number]

Cite the page containing the supporting information.
If page information is unavailable, cite only the filename.

Write clear, accurate and well-structured answers.
"""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        timeout: float = 90.0,
        max_tokens: int = 3000,
        temperature: float = 0.1,
    ):
        self.api_key = (
            api_key or os.getenv("GROQ_API_KEY", "")
        ).strip()

        self.model = (
            model or os.getenv(
                "GROQ_MODEL",
                "openai/gpt-oss-120b",
            )
        ).strip()

        self.timeout = timeout
        self.max_tokens = max_tokens
        self.temperature = temperature

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    @staticmethod
    def _build_context(
        retrieved_chunks: list[dict[str, Any]],
    ) -> str:
        if not retrieved_chunks:
            return ""

        context_parts = []

        for index, chunk in enumerate(retrieved_chunks, start=1):
            text = (
                chunk.get("text")
                or chunk.get("extracted_text")
                or ""
            )

            if not isinstance(text, str) or not text.strip():
                continue

            filename = (
                chunk.get("filename")
                or chunk.get("source")
                or "Unknown document"
            )

            page_number = chunk.get("page_number")
            page_label = (
                f"Page: {page_number}"
                if page_number is not None
                else "Page: unavailable"
            )

            content_type = chunk.get("content_type", "text")
            chunk_index = chunk.get("chunk_index", index)

            context_parts.append(
                f"""
--- DOCUMENT EXCERPT {index} ---
Filename: {filename}
{page_label}
Content type: {content_type}
Chunk: {chunk_index}

{text.strip()}
"""
            )

        return "\n".join(context_parts)

    def _build_messages(
        self,
        question: str,
        context: str,
        conversation_history: list[dict[str, str]] | None = None,
    ) -> list[dict[str, str]]:

        messages = [
            {
                "role": "system",
                "content": self.SYSTEM_PROMPT,
            }
        ]

        # Keep only recent user messages for conversational
        # reference resolution. Do not use previous AI answers
        # as evidence about the uploaded document.
        if conversation_history:
            recent_user_messages = [
                message
                for message in conversation_history[-8:]
                if isinstance(message, dict)
                and message.get("role") == "user"
                and isinstance(message.get("content"), str)
                and message["content"].strip()
            ]

            for message in recent_user_messages[-3:]:
                messages.append({
                    "role": "user",
                    "content": message["content"][:2000],
                })

        user_prompt = f"""
Answer the current question using the retrieved document
excerpts below.

CURRENT QUESTION:
{question}

RETRIEVED DOCUMENT EXCERPTS:
{context}

IMPORTANT:
- Use only these excerpts for document-specific facts.
- Do not introduce unrelated topics.
- Do not assume that missing pages contain particular content.
- If the excerpts do not support an answer, say so.
- Add filename and page citations to supported claims.
"""

        messages.append({
            "role": "user",
            "content": user_prompt,
        })

        return messages

    async def generate_answer(
        self,
        question: str,
        retrieved_chunks: list[dict[str, Any]],
        conversation_history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        if not self.is_configured:
            raise GenerationError(
                "GROQ_API_KEY is missing. Configure it in your .env file."
            )

        if not retrieved_chunks:
            return {
                "answer": (
                    "I could not find relevant information in the "
                    "selected document to answer this question. "
                    "Try asking about a specific heading or topic."
                ),
                "sources": [],
                "model": self.model,
                "status": "no_context",
            }

        context = self._build_context(retrieved_chunks)

        if not context.strip():
            return {
                "answer": (
                    "The retrieved document results did not contain "
                    "usable text. Visual content may require image "
                    "interpretation through the vision service."
                ),
                "sources": [],
                "model": self.model,
                "status": "no_context",
            }

        messages = self._build_messages(
            question=question.strip(),
            context=context,
            conversation_history=conversation_history,
        )

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_completion_tokens": self.max_tokens,
        }

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        try:
            async with httpx.AsyncClient(
                timeout=self.timeout
            ) as client:
                response = await client.post(
                    self.API_URL,
                    json=payload,
                    headers=headers,
                )
                response.raise_for_status()
                result = response.json()

            choices = result.get("choices", [])

            if not choices:
                raise GenerationError(
                    "Groq returned no completion choices."
                )

            answer = (
                choices[0]
                .get("message", {})
                .get("content")
            )

            if isinstance(answer, list):
                answer = "".join(
                    item.get("text", "")
                    for item in answer
                    if isinstance(item, dict)
                    and isinstance(item.get("text"), str)
                )

            if not isinstance(answer, str) or not answer.strip():
                raise GenerationError(
                    "Groq returned an empty answer."
                )

            return {
                "answer": answer.strip(),
                "sources": self._extract_sources(retrieved_chunks),
                "model": self.model,
                "status": "success",
            }

        except httpx.TimeoutException as exc:
            raise GenerationError(
                "Groq API request timed out."
            ) from exc

        except httpx.HTTPStatusError as exc:
            error_text = exc.response.text[:1000]

            logger.error(
                "Groq HTTP error %s: %s",
                exc.response.status_code,
                error_text,
            )

            raise GenerationError(
                f"Groq API error: HTTP {exc.response.status_code}"
            ) from exc

        except httpx.RequestError as exc:
            raise GenerationError(
                f"Could not connect to Groq: {exc}"
            ) from exc

        except (ValueError, KeyError, TypeError) as exc:
            raise GenerationError(
                f"Invalid Groq response: {exc}"
            ) from exc

    @staticmethod
    def _extract_sources(
        retrieved_chunks: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:

        sources = []
        seen = set()

        for chunk in retrieved_chunks:
            filename = (
                chunk.get("filename")
                or chunk.get("source")
            )

            page_number = chunk.get("page_number")

            if not filename:
                continue

            key = (filename, page_number)

            if key in seen:
                continue

            seen.add(key)

            sources.append({
                "filename": filename,
                "page_number": page_number,
                "content_type": chunk.get("content_type"),
            })

        return sources

    async def health_check(self) -> dict[str, Any]:
        return {
            "configured": self.is_configured,
            "model": self.model,
            "provider": "Groq",
            "api_url": self.API_URL,
        }


generation_service = GenerationService()