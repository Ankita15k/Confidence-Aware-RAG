from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from backend.app.core.config import (
    GENERATION_DEVICE,
    GENERATION_MAX_NEW_TOKENS,
    GENERATION_MODEL,
    GENERATION_TEMPERATURE,
)


class AnswerGenerator:
    """Generate answers using retrieved RAG evidence."""

    def __init__(self) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(
            GENERATION_MODEL
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            GENERATION_MODEL
        )

        self.model.to(GENERATION_DEVICE)
        self.model.eval()

    def generate(
        self,
        query: str,
        results: list[dict[str, Any]],
    ) -> dict[str, Any]:

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if not results:
            return {
                "answer": (
                    "Insufficient evidence was retrieved "
                    "to answer this question."
                ),
                "sources": [],
            }

        context_parts = []
        sources = []

        for index, result in enumerate(results, start=1):
            metadata = result.get("metadata", {})
            text = metadata.get("text", "").strip()

            if not text:
                continue

            context_parts.append(
                f"[Source {index}]\n{text}"
            )

            sources.append({
                "source_id": index,
                "text": text,
                "score": result.get("score"),
                "metadata": metadata,
            })

        if not context_parts:
            return {
                "answer": "No usable evidence was retrieved.",
                "sources": [],
            }

        context = "\n\n".join(context_parts)

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a factual question-answering assistant. "
                    "Answer using only the supplied context. "
                    "Do not invent facts. "
                    "If the context does not contain enough evidence, "
                    "clearly state that the evidence is insufficient. "
                    "Cite supporting sources using [Source N]."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Context:\n{context}\n\n"
                    f"Question: {query}\n\n"
                    "Provide a concise, evidence-based answer."
                ),
            },
        ]

        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=4096,
        )

        inputs = {
            key: value.to(GENERATION_DEVICE)
            for key, value in inputs.items()
        }

        generation_kwargs = {
            "max_new_tokens": GENERATION_MAX_NEW_TOKENS,
            "pad_token_id": self.tokenizer.eos_token_id,
        }

        if GENERATION_TEMPERATURE > 0:
            generation_kwargs.update({
                "do_sample": True,
                "temperature": GENERATION_TEMPERATURE,
            })
        else:
            generation_kwargs["do_sample"] = False

        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                **generation_kwargs,
            )

        generated_tokens = output[0][inputs["input_ids"].shape[1]:]

        answer = self.tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True,
        ).strip()

        return {
            "answer": answer,
            "sources": sources,
        }


_generator = None


def get_generator() -> AnswerGenerator:
    """Load the generation model lazily."""

    global _generator

    if _generator is None:
        _generator = AnswerGenerator()

    return _generator


def generate_answer(
    query: str,
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Public interface for RAG answer generation."""

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")

    if not results:
        return {
            "answer": (
                "Insufficient evidence was retrieved "
                "to answer this question."
            ),
            "sources": [],
        }

    has_usable_evidence = any(
        isinstance(result.get("metadata"), dict)
        and isinstance(result["metadata"].get("text"), str)
        and result["metadata"]["text"].strip()
        for result in results
    )

    if not has_usable_evidence:
        return {
            "answer": "No usable evidence was retrieved.",
            "sources": [],
        }

    return get_generator().generate(query, results)