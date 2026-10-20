"""Unit tests for the context-aware KenlmTokenWeigher.

These use a tiny deterministic fake language model (no KenLM / no model
download) so they exercise the weigher's logic: witness-stream reconstruction,
per-column context, length-fair conditional scoring, and the weight mapping.
"""
from pydurma.weighers.token_weigher_kenlm import KenlmTokenWeigher, to_lm_tokens


class FakeLM:
    """Scores a space-separated syllable string as a sum of per-token log10
    probabilities. A token gets a high (near-zero) score when it forms one of
    the ``good_bigrams`` with its predecessor, otherwise a low default."""

    def __init__(self, good_bigrams):
        self.good = set(good_bigrams)

    def score(self, text, bos=False, eos=False):
        toks = text.split()
        s = 0.0
        for i, t in enumerate(toks):
            if i > 0 and f"{toks[i - 1]} {t}" in self.good:
                s += -0.1
            else:
                s += -2.0
        return s


def _tok(surface):
    return (0, 0, 1, surface)


def test_to_lm_tokens_strips_tsheg_and_splits_shad():
    assert to_lm_tokens("བོད་") == ["བོད"]
    assert to_lm_tokens("བོད་སྐད་") == ["བོད", "སྐད"]
    assert to_lm_tokens("བོད་སྐད།") == ["བོད", "སྐད", "།"]
    assert to_lm_tokens("") == []


def test_fluent_reading_wins_in_context():
    # column 1 is a variant: witness 0 reads ག (forms fluent "ཀ ག"),
    # witness 1 reads ཨ (no fluent bigram). Shared context ཀ ... ན.
    matrix = [
        [_tok("ཀ"), _tok("ཀ")],   # shared context
        [_tok("ག"), _tok("ཨ")],   # the variant
        [_tok("ན"), _tok("ན")],   # shared context
    ]
    w = KenlmTokenWeigher(model=FakeLM({"ཀ ག"}), context=4)
    w.prepare(matrix)

    # identical context columns -> uniform, not scored
    assert w.weigh(matrix[0]) == [100, 100]
    assert w.weigh(matrix[2]) == [100, 100]

    variant = w.weigh(matrix[1])
    assert variant[0] == 100          # fluent reading is the best -> 100
    assert variant[1] < variant[0]    # the non-fluent reading is penalised


def test_gap_abstains():
    # witness 1 omits the token (gap) at the variant column
    matrix = [
        [_tok("ཀ"), _tok("ཀ")],
        [_tok("ག"), None],
        [_tok("ན"), _tok("ན")],
    ]
    w = KenlmTokenWeigher(model=FakeLM({"ཀ ག"}), context=4, weight_gap=None)
    w.prepare(matrix)
    variant = w.weigh(matrix[1])
    assert variant[0] == 100
    assert variant[1] is None         # gap -> abstain (defer to other weighers)


def test_length_fairness_longer_reading_not_penalised():
    # witness 1's reading is two syllables, both fluent; witness 0's is one
    # syllable and non-fluent. The mean-per-token normalisation must let the
    # longer (more complete) fluent reading win rather than penalising length.
    matrix = [
        [_tok("ཀ"), _tok("ཀ")],
        [_tok("ཟ"), _tok("ག་ན")],   # w0: ཟ (bad);  w1: ག ན (both fluent after ཀ/ག)
        [_tok("ར"), _tok("ར")],
    ]
    w = KenlmTokenWeigher(model=FakeLM({"ཀ ག", "ག ན", "ན ར"}), context=4)
    w.prepare(matrix)
    variant = w.weigh(matrix[1])
    assert variant[1] == 100          # the longer, fluent reading wins
    assert variant[0] < variant[1]
