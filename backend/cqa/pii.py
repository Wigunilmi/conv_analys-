"""Lightweight regex masking for PII before persistence and LLM calls."""

from __future__ import annotations

import re

EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
CARD_RE = re.compile(r"(?<!\d)\d{4}(?:[\s-]\d{4}){3}(?!\d)|(?<!\d)\d{16}(?!\d)")
IIN_RE = re.compile(r"(?<!\d)\d{12}(?!\d)")
PHONE_RE = re.compile(r"(?<!\d)(?:\+7|8)(?:[\s\-()]*\d){10}(?!\d)")


def mask_pii(text: str) -> str:
    """Replace emails, 16-digit cards, 12-digit IINs, and KZ/RU phones with placeholders."""
    if not text:
        return text
    masked = EMAIL_RE.sub("[EMAIL]", text)
    masked = CARD_RE.sub("[CARD]", masked)
    masked = IIN_RE.sub("[IIN]", masked)
    masked = PHONE_RE.sub("[PHONE]", masked)
    return masked


def mask_conversation_pii(conversation: dict) -> dict:
    """Return a shallow copy of conversation with PII masked in every transcript turn."""
    transcript = conversation.get("transcript")
    if not isinstance(transcript, list):
        return conversation
    return {
        **conversation,
        "transcript": [
            {**turn, "text": mask_pii(turn["text"])}
            if isinstance(turn, dict) and isinstance(turn.get("text"), str)
            else turn
            for turn in transcript
        ],
    }
