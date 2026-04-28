"""
emoecho.nlp.scorer
~~~~~~~~~~~~~~~~~~
Maps a processed utterance to a 5-dimensional emotion score.

Score per dimension d:
    score_d = mean( intensity_i * sign_i * lexicon_d(word_i) )
              for all words_i found in the lexicon

where sign_i = -1 if token is negated, +1 otherwise.

Returns a numpy array of shape (5,) with values in [-1, +1].
Empty utterances return the zero vector.
"""

from __future__ import annotations

import numpy as np

from .lexicon import LEXICON, N_DIMS
from .processor import process


def score_utterance(text: str) -> np.ndarray:
    """
    Convert *text* to a 5D emotion score vector.

    Parameters
    ----------
    text : str
        Any natural language utterance (English).

    Returns
    -------
    np.ndarray, shape (5,)
        [valence, dominance, novelty, social_orientation, temporal_focus]
        Clamped to [-1, +1].
    """
    tokens = process(text)
    contributions: list[np.ndarray] = []

    for tok in tokens:
        entry = LEXICON.get(tok.text)
        if entry is None:
            continue
        scores = np.array(entry, dtype=float)
        sign = -1.0 if tok.negated else 1.0
        contributions.append(sign * tok.intensity * scores)

    if not contributions:
        return np.zeros(N_DIMS, dtype=float)

    result = np.mean(contributions, axis=0)
    return np.clip(result, -1.0, 1.0)


def score_batch(utterances: list[str]) -> np.ndarray:
    """
    Score a list of utterances.

    Returns
    -------
    np.ndarray, shape (N, 5)
    """
    return np.stack([score_utterance(u) for u in utterances])
