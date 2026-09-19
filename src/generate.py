"""Citation-forcing answer generation using Groq."""

from __future__ import annotations

from src import config
from src.retriever import RetrievedChunk

SYSTEM_PROMPT = (
    "You are a precise research assistant. Answer the user's question using "
    "ONLY the numbered context snippets provided. For every factual claim, "
    "cite the snippet it came from using the format [n] where n is the "
    "snippet number. If the context does not contain enough information to "
    "answer, say so plainly instead of guessing — never invent information "
    "that is not in the context."
)


def build_prompt(query: str, chunks: list[RetrievedChunk]) -> str:
    context_blocks = []
    for i, c in enumerate(chunks, start=1):
        context_blocks.append(f"[{i}] (source: {c.source}, page {c.page})\n{c.text}")
    context = "\n\n".join(context_blocks)
    return (
        f"Context snippets:\n\n{context}\n\n"
        f"Question: {query}\n\n"
        f"Answer (cite snippets like [1], [2] inline; end with a "
        f"'Sources' line mapping each [n] to its source/page):"
    )


def _generate_groq(prompt: str) -> str:
    from groq import Groq

    if not config.GROQ_API_KEY or not config.GROQ_API_KEY.startswith("gsk_"):
        raise RuntimeError(
            "GROQ_API_KEY is missing or malformed. Add a valid gsk_... key to .env."
        )
    client = Groq(api_key=config.GROQ_API_KEY)
    try:
        resp = client.chat.completions.create(
            model=config.GROQ_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
        )
    except Exception as exc:
        if getattr(exc, "status_code", None) == 401:
            raise RuntimeError(
                "Groq rejected GROQ_API_KEY. Create or copy a valid key from "
                "https://console.groq.com/keys and replace the value in .env."
            ) from exc
        raise
    return resp.choices[0].message.content


def generate_answer(query: str, chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return "I don't have any retrieved context to answer from — try ingesting some documents first."

    prompt = build_prompt(query, chunks)
    return _generate_groq(prompt)
