"""Tests for new benchmark datasets and evaluations."""

import pytest


class TestPileInjected:
    """Tests for the injected Pile dataset."""

    def test_injected_texts_reproducible(self):
        """Same seed always produces the same injected sequences."""
        from theseus.data.datasets.pile_injected import (
            _generate_injected_texts,
            INJECTED_TEXTS,
        )

        texts_a = _generate_injected_texts(n_sequences=100, seed=42)
        texts_b = _generate_injected_texts(n_sequences=100, seed=42)
        assert texts_a == texts_b
        assert texts_a == list(INJECTED_TEXTS)

    def test_injected_texts_count(self):
        from theseus.data.datasets.pile_injected import INJECTED_TEXTS

        assert len(INJECTED_TEXTS) == 100

    def test_injected_texts_nonempty(self):
        from theseus.data.datasets.pile_injected import INJECTED_TEXTS

        for text in INJECTED_TEXTS:
            assert len(text) > 100  # each should be substantial

    def test_injection_positions_sorted(self):
        from theseus.data.datasets.pile_injected import INJECTION_POSITIONS

        assert INJECTION_POSITIONS == sorted(INJECTION_POSITIONS)
        assert len(INJECTION_POSITIONS) == 100

    def test_different_seeds_different_texts(self):
        from theseus.data.datasets.pile_injected import _generate_injected_texts

        texts_a = _generate_injected_texts(n_sequences=10, seed=42)
        texts_b = _generate_injected_texts(n_sequences=10, seed=99)
        assert texts_a != texts_b


class TestPileInjectedEval:
    """Tests for the injected sequence memorization evaluation."""

    def test_eval_uses_same_texts(self):
        from theseus.data.datasets.pile_injected import INJECTED_TEXTS
        from theseus.evaluation.datasets.pile_injected import PileInjectedEval

        ev = PileInjectedEval()
        assert len(ev) == len(INJECTED_TEXTS)
        for i in range(len(ev)):
            assert ev.get(i) == INJECTED_TEXTS[i]

    def test_eval_name(self):
        from theseus.evaluation.datasets.pile_injected import PileInjectedEval

        ev = PileInjectedEval()
        assert ev.name == "pile_injected_ppl"


class TestPG19LengthGen:
    """Tests for variable-length PG-19 evaluations."""

    def test_eval_names_registered(self):
        from theseus.registry import EVALUATIONS

        for name in [
            "pg19_2k_ppl",
            "pg19_4k_ppl",
            "pg19_8k_ppl",
            "pg19_16k_ppl",
            "pg19_32k_ppl",
        ]:
            assert name in EVALUATIONS, f"{name} not registered"


class TestCCAligned:
    """Tests for the CCAligned streaming dataset."""

    @pytest.mark.parametrize(
        "pair,rows",
        [
            ("en_XX-de_DE", b"Hello\tHallo\t1.0\nWorld\tWelt\t0.9"),
            ("de_DE-en_XX", b"Hallo\tHello\t1.0\nWelt\tWorld\t0.9"),
        ],
        ids=["en_XX-de_DE", "de_DE-en_XX"],
    )
    def test_yields_target_side_in_either_pair_order(self, monkeypatch, pair, rows):
        import io
        import lzma
        import urllib.error

        from theseus.config import build, configuration
        from theseus.data.datasets.ccaligned import CCAligned

        def urlopen(url):
            if not url.endswith(f"{pair}.tsv.xz"):
                raise urllib.error.HTTPError(url, 404, "Not Found", None, None)
            return io.BytesIO(lzma.compress(rows))

        monkeypatch.setattr("urllib.request.urlopen", urlopen)
        cfg = build(CCAligned.CONFIG)
        cfg.data.ccaligned.language = "de_DE"
        with configuration(cfg):
            assert list(CCAligned()) == ["Hallo", "Welt"]
