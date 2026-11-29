"""UTN #61 output normalization (samdei_type.utn61) and its use in Converter.nbest. Offline: no model."""
import json
import unittest
from pathlib import Path

from samdei_type import utn61
from samdei_type.khnormal import khnormal
from samdei_type.utn61 import clean_nbest, is_valid, normalize, violations

POLICY = {"deprecated_char", "discouraged_char"}

VALID = "ខ្ញុំ"
STRAY_COENG = "ខ្ញុំ្"         # a coeng with nothing after it
TWO_VOWELS = "ទៅា"            # two dependent vowels
NO_BASE = "ទៅ ា"              # a vowel sign after a space
REORDER = "កា្រ"          # the vowel stored before the coeng: normalize() puts the coeng first
FIXED = "ក្រា"
COENG_DA, COENG_TA = "ស្ដី", "ស្តី"


class TestCases(unittest.TestCase):
    def test_reference_cases(self):
        """normalize, is_valid and the reason codes equal the reference checker's on every case of the fixture."""
        cases = json.loads((Path(__file__).parent / "utn61_cases.json").read_text(encoding="utf-8"))["cases"]
        self.assertGreater(len(cases), 1000)
        for group, text, norm, ok, codes in cases:
            with self.subTest(group=group, text=text.encode("unicode_escape").decode()):
                self.assertEqual(normalize(text), norm)
                self.assertEqual(is_valid(text), ok)
                self.assertEqual(sorted({c for _, c in violations(text)}), sorted(set(codes) - POLICY))

    def test_codes_known(self):
        for text in (STRAY_COENG, TWO_VOWELS, NO_BASE):
            for _, code in violations(text):
                self.assertIn(code, utn61.CODES)


class TestNormalize(unittest.TestCase):
    def test_coeng_da_and_ta_kept(self):
        self.assertEqual(normalize(COENG_DA), COENG_DA)
        self.assertEqual(normalize(COENG_TA), COENG_TA)
        self.assertNotEqual(khnormal(COENG_DA), COENG_DA)  # SIL khnormal itself rewrites DA to TA
        self.assertTrue(is_valid(COENG_DA) and is_valid(COENG_TA))

    def test_order_fixed(self):
        self.assertFalse(is_valid(REORDER))
        self.assertEqual(normalize(REORDER), FIXED)
        self.assertTrue(is_valid(FIXED))

    def test_failures(self):
        self.assertEqual({c for _, c in violations(STRAY_COENG)}, {"stray_coeng"})
        self.assertEqual({c for _, c in violations(TWO_VOWELS)}, {"two_vowels"})
        self.assertEqual({c for _, c in violations(NO_BASE)}, {"no_base"})
        for text in (STRAY_COENG, TWO_VOWELS, NO_BASE):
            self.assertFalse(is_valid(text))
            self.assertFalse(is_valid(normalize(text)))   # normalization cannot repair these

    def test_policy(self):
        self.assertFalse(is_valid("ឣ"))   # deprecated independent vowel
        self.assertFalse(is_valid("ក៓"))  # discouraged sign

    def test_non_khmer_passes(self):
        for text in ("", "ok bye", "5,000 riel", "អត់មាន wifi ទេ", "😀"):
            self.assertTrue(is_valid(text))
            self.assertEqual(normalize(text), text)


class TestCleanNbest(unittest.TestCase):
    def test_lower_candidate_failures_dropped(self):
        """The failure kinds seen in lower n-best candidates of the released models (stray coeng, two vowels, a mark
        with no base) are dropped; the valid candidates keep their order and scores."""
        hyps = [(VALID, -1.0), (STRAY_COENG, -2.0), ("ខ្ញុំ ទៅ", -3.0), (TWO_VOWELS, -4.0), (NO_BASE, -5.0)]
        self.assertEqual(clean_nbest(hyps), [(VALID, -1.0), ("ខ្ញុំ ទៅ", -3.0)])

    def test_normalized_and_merged(self):
        self.assertEqual(clean_nbest([(REORDER, -1.0), ("ក្រ", -2.0)]), [(FIXED, -1.0), ("ក្រ", -2.0)])
        self.assertEqual(clean_nbest([(FIXED, -1.0), (REORDER, -1.5), ("ក្រ", -2.0)]), [(FIXED, -1.0), ("ក្រ", -2.0)])

    def test_da_and_ta_not_merged(self):
        self.assertEqual(clean_nbest([(COENG_DA, -1.0), (COENG_TA, -2.0)]), [(COENG_DA, -1.0), (COENG_TA, -2.0)])

    def test_top_failure_falls_to_next(self):
        self.assertEqual(clean_nbest([(TWO_VOWELS, -0.5), (VALID, -1.0)]), [(VALID, -1.0)])

    def test_none_valid(self):
        bad = [(STRAY_COENG, -1.0), (TWO_VOWELS, -2.0)]
        self.assertEqual(clean_nbest(bad), [])
        self.assertEqual(clean_nbest(bad, fallback="knhom"), [("knhom", float("-inf"))])
        self.assertEqual(clean_nbest(bad, fallback=NO_BASE), [])      # an invalid fallback is not returned either
        self.assertEqual(clean_nbest([(VALID, -1.0)], fallback="knhom"), [(VALID, -1.0)])

    def test_everything_returned_is_valid(self):
        cases = json.loads((Path(__file__).parent / "utn61_cases.json").read_text(encoding="utf-8"))["cases"]
        texts = [c[1] for c in cases]
        for i in range(0, len(texts) - 3, 3):
            for text, _ in clean_nbest([(t, -1.0) for t in texts[i:i + 3]], fallback=texts[i + 3]):
                self.assertTrue(is_valid(text))

    def test_empty_and_latin(self):
        self.assertEqual(clean_nbest([]), [])
        self.assertEqual(clean_nbest([("ok", -1.0), ("ok", -2.0)]), [("ok", -1.0)])


class _FakeOnnx:
    """Stands in for the int8 ONNX graphs: a fixed n-best list per piece."""
    def __init__(self, lists):
        self.lists = lists

    def beam(self, piece, k=5):
        return list(self.lists[piece])


class TestConverterUsesIt(unittest.TestCase):
    def _conv(self, lists):
        from samdei_type.pipeline import Converter
        conv = object.__new__(Converter)   # no model: only the decoding steps after the beam search
        conv.onnx, conv.reranker, conv.beam = _FakeOnnx(lists), None, 5
        return conv

    def test_all_invalid_gives_the_romanized_piece(self):
        conv = self._conv({"tv": [(STRAY_COENG, -1.0), (TWO_VOWELS, -2.0)], "b": [(COENG_DA, -1.0)]})
        conv.pieces = lambda text, chunk=True: ["tv", "b"]
        self.assertEqual(conv.convert("tv b"), f"tv {COENG_DA}")

    def test_nbest_and_convert(self):
        conv = self._conv({"a": [(TWO_VOWELS, -0.5), (REORDER, -1.0), (FIXED, -1.2)], "b": [(COENG_DA, -1.0)]})
        self.assertEqual(conv.nbest(["a", "b"]), [[(FIXED, -1.0)], [(COENG_DA, -1.0)]])
        conv.pieces = lambda text, chunk=True: ["a", "b"]
        out = conv.convert("a b")
        self.assertEqual(out, f"{FIXED} {COENG_DA}")
        self.assertTrue(is_valid(out))


if __name__ == "__main__":
    unittest.main()
