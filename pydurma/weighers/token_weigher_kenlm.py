import re
from typing import List, Optional

from pydurma.tokenizer import Token
from pydurma.aligners.aligner import TokenMatrix
from pydurma.weighers.token_weigher import TokenWeigher

# Tibetan letters (same set used by the OCR-edition normaliser): base letters,
# subjoined forms, vowel signs, om/visarga, etc. A "syllable" for the language
# model is a maximal run of these (the tsheg/space separators are dropped);
# the shad "།" (U+0F0D) is a token of its own, matching the syllable KenLM
# vocabulary (openpecha/BoKenlm-syl-*).
_LETTERS = "\u0f00\u0f39\u0f40-\u0f6c\u0f71-\u0fbc"
_LM_TOK = re.compile(r"[" + _LETTERS + r"]+|\u0f0d")

# default: the Sanskrit-aware syllable KenLM trained on this exact whole-cluster
# tokenization (whole Sanskrit stacks in-vocab, punctuation ignored)
_DEFAULT_REPO = "BDRC/BoKenlm-syl-wholeskt"
_DEFAULT_FILE = "BoKenlm-syl-wholeskt.arpa"


def to_lm_tokens(surface: Optional[str]) -> List[str]:
    """Split a (possibly merged, multi-syllable) cell surface into KenLM tokens."""
    if not surface:
        return []
    return _LM_TOK.findall(surface)


class KenlmTokenWeigher(TokenWeigher):
    """
    Context-aware weigher: scores each reading in a column with a syllable
    n-gram KenLM, *in the context of its own witness's surrounding syllables*.

    Motivation
    ----------
    ``TokenCountWeigher`` (popularity / majority) is decisive when many witnesses
    agree, but it is uninformative in the low-N regime (2-3 witnesses) where
    there is often no majority. There, intrinsic fluency is the better signal:
    the reading that fits its neighbours best under a language model is usually
    the correct one. This weigher provides that signal.

    How it scores
    -------------
    For a cell containing the syllables ``cell`` with left/right context taken
    from the *same witness*'s reconstructed syllable stream, the "fit" is the
    length-normalised conditional log-probability contribution of the cell::

        fit = ( score(left + cell + right) - score(left + right) ) / len(cell)

    This isolates how well the reading sits between its neighbours and is fair
    to readings of different syllable length (dividing by ``len(cell)``), which
    matters because annotators tend to prefer the *more complete* witness —
    length should be judged by the count/gap weigher, not penalised here.

    Within a column the best fit gets weight 100 and the others decay by one
    order of magnitude per log10 of fluency gap (``100 * 10 ** (fit - best)``),
    so near-ties stay close to 100 and clear losers drop sharply.

    Gaps (a witness that omits the token) and non-scorable cells (pure
    punctuation other than shad) get ``weight_gap`` (``None`` by default, i.e.
    this weigher abstains and defers to the other weighers for that witness).
    """

    def __init__(
        self,
        model=None,
        model_path: Optional[str] = None,
        repo_id: str = _DEFAULT_REPO,
        filename: str = _DEFAULT_FILE,
        context: int = 4,
        weight_gap: Optional[int] = None,
        relative: bool = True,
    ):
        super().__init__(relative)
        if model is None:
            import kenlm

            if model_path is None:
                from huggingface_hub import hf_hub_download

                model_path = hf_hub_download(repo_id, filename)
            model = kenlm.Model(model_path)
        self.model = model
        self.context = context
        self.weight_gap = weight_gap
        # id(matrix_row) -> precomputed per-witness weights
        self._row_weights: dict = {}

    # ------------------------------------------------------------------
    # precomputation (needs the whole matrix for cross-column context)
    # ------------------------------------------------------------------

    def prepare(self, token_matrix: TokenMatrix) -> None:
        self._row_weights = {}
        if not token_matrix:
            return
        nb_wit = len(token_matrix[0])
        # reconstruct each witness's syllable stream and remember, for every
        # (row, witness) cell, the span it occupies in that stream
        seqs: List[List[str]] = [[] for _ in range(nb_wit)]
        spans: dict = {}
        for r, row in enumerate(token_matrix):
            for w in range(nb_wit):
                tok = row[w]
                if tok is None:
                    continue
                lmtoks = to_lm_tokens(tok[3] if len(tok) > 3 else "")
                start = len(seqs[w])
                seqs[w].extend(lmtoks)
                spans[(r, w)] = (start, start + len(lmtoks))
        for r, row in enumerate(token_matrix):
            self._row_weights[id(row)] = self._weigh_row(r, row, nb_wit, seqs, spans)

    def _fit(self, seq: List[str], start: int, end: int) -> Optional[float]:
        if end <= start:
            return None
        c = self.context
        left = seq[max(0, start - c):start]
        right = seq[end:end + c]
        cell = seq[start:end]
        with_cell = self.model.score(" ".join(left + cell + right), bos=False, eos=False)
        if left or right:
            without = self.model.score(" ".join(left + right), bos=False, eos=False)
        else:
            without = 0.0
        return (with_cell - without) / len(cell)

    def _weigh_row(self, r, row, nb_wit, seqs, spans) -> List[Optional[int]]:
        # fast path: a column where every present witness has the same surface
        # carries no information -> uniform, no scoring
        surfaces = set()
        has_gap = False
        for w in range(nb_wit):
            tok = row[w]
            if tok is None:
                has_gap = True
            else:
                surfaces.add(tok[3] if len(tok) > 3 else "")
        if not has_gap and len(surfaces) <= 1:
            return [100] * nb_wit

        fits: List[Optional[float]] = []
        for w in range(nb_wit):
            tok = row[w]
            if tok is None:
                fits.append(None)
                continue
            span = spans.get((r, w))
            if span is None:
                fits.append(None)
                continue
            fits.append(self._fit(seqs[w], span[0], span[1]))

        scorable = [f for f in fits if f is not None]
        if not scorable:
            return [None] * nb_wit
        best = max(scorable)
        weights: List[Optional[int]] = []
        for f in fits:
            if f is None:
                weights.append(self.weight_gap)
            else:
                weights.append(int(round(100 * (10 ** (f - best)))))
        return weights

    # ------------------------------------------------------------------

    def weigh(self, column: List[Token]) -> List[Optional[int]]:
        # prepare() stored the result keyed by the row object's identity
        return self._row_weights.get(id(column), [None] * len(column))
