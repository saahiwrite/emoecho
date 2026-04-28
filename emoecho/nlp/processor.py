"""
emoecho.nlp.processor
~~~~~~~~~~~~~~~~~~~~~
Text preprocessing for the EmoEcho NLP pipeline.

Applies (in order):
    1. Tokenization and lowercasing
    2. Negation window detection  (3-token lookahead, inverts dimension signs)
    3. Intensity modifier scaling (very/extremely ×1.5, slightly ×0.6)

Reference:
    Mohammad & Turney (2013) — NRC lexicon design.
    Zhu et al. (2021) — negation handling in dialogue emotion detection.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# ── Negation cues ──────────────────────────────────────────────────────────────
NEGATION_CUES: set[str] = {
    "not", "no", "never", "neither", "nor", "nobody", "nothing", "nowhere",
    "hardly", "barely", "scarcely", "without", "cannot", "can't", "won't",
    "don't", "doesn't", "didn't", "isn't", "wasn't", "weren't", "haven't",
    "hasn't", "hadn't", "shouldn't", "wouldn't", "couldn't", "n't",
}

# Negation window: how many tokens after a negation cue to flip polarity
NEGATION_WINDOW = 3

# Clause-ending punctuation that resets the negation window
CLAUSE_ENDS: set[str] = {".", ",", "!", "?", ";", "but", "however", "although", "yet"}

# ── Intensity modifiers ────────────────────────────────────────────────────────
INTENSIFIERS: dict[str, float] = {
    "very":       1.50,
    "extremely":  1.50,
    "incredibly":  1.45,
    "absolutely":  1.40,
    "completely":  1.35,
    "totally":    1.30,
    "really":     1.25,
    "quite":      1.15,
    "pretty":     1.10,
    "somewhat":   0.75,
    "slightly":   0.60,
    "a":          0.80,   # "a bit", "a little"
    "little":     0.65,
    "bit":        0.70,
    "kind":       0.70,   # "kind of"
    "sort":       0.70,   # "sort of"
    "rather":     0.85,
}


@dataclass(frozen=True)
class Token:
    text: str
    negated: bool
    intensity: float   # multiplicative scaling factor


def tokenize(text: str) -> list[str]:
    """
    Lowercase and split on whitespace / punctuation.
    Contractions like "can't" are split into "ca" + "n't" to surface the
    negation cue.
    """
    text = text.lower()
    # Expand common contractions so negation cues are surface-visible
    contractions = {
        "can't": "cannot",
        "won't": "will not",
        "don't": "do not",
        "doesn't": "does not",
        "didn't": "did not",
        "isn't": "is not",
        "wasn't": "was not",
        "weren't": "were not",
        "haven't": "have not",
        "hasn't": "has not",
        "hadn't": "had not",
        "shouldn't": "should not",
        "wouldn't": "would not",
        "couldn't": "could not",
        "i'm": "i am",
        "i've": "i have",
        "i'll": "i will",
        "it's": "it is",
    }
    for short, expanded in contractions.items():
        text = text.replace(short, expanded)
    # Tokenize: keep alphanumeric runs and punctuation marks separately
    return re.findall(r"[a-z0-9]+|[.,!?;]", text)


def annotate(tokens: list[str]) -> list[Token]:
    """
    Walk through tokens and attach negation + intensity information.

    Negation state is activated by any NEGATION_CUE and remains active for
    NEGATION_WINDOW tokens, resetting at clause boundaries (CLAUSE_ENDS).

    Intensity is computed from the immediately preceding modifier; if no
    modifier precedes, intensity=1.0.
    """
    annotated: list[Token] = []
    neg_countdown = 0          # tokens remaining in negation window
    pending_intensity = 1.0   # carries forward from a modifier token

    for i, tok in enumerate(tokens):
        # ── Check for clause boundary (resets negation) ──
        if tok in CLAUSE_ENDS:
            neg_countdown = 0
            annotated.append(Token(text=tok, negated=False, intensity=1.0))
            continue

        # ── Check for negation cue ──
        if tok in NEGATION_CUES:
            neg_countdown = NEGATION_WINDOW
            annotated.append(Token(text=tok, negated=False, intensity=1.0))
            continue

        # ── Check for intensity modifier ──
        if tok in INTENSIFIERS:
            pending_intensity = INTENSIFIERS[tok]
            annotated.append(Token(text=tok, negated=False, intensity=1.0))
            continue

        # ── Regular content token ──
        is_negated = neg_countdown > 0
        annotated.append(Token(
            text=tok,
            negated=is_negated,
            intensity=pending_intensity,
        ))

        # Decay negation window and reset intensity
        if neg_countdown > 0:
            neg_countdown -= 1
        pending_intensity = 1.0

    return annotated


def process(text: str) -> list[Token]:
    """Full preprocessing: tokenize → annotate. Returns list of Tokens."""
    return annotate(tokenize(text))
