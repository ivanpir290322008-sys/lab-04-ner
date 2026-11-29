import unittest
from collections import Counter

from src.core import *


class Checks(unittest.TestCase):
    def test_corpus(self):
        rows = generate()
        self.assertGreaterEqual(len(rows), 120)
        self.assertGreaterEqual(sum(not r['entities'] for r in rows), 30)
        sizes = Counter(e[2] for r in rows for e in r['entities'])
        self.assertTrue(all(sizes[t] >= 25 for t in TYPES))
        groups = {}
        for r in rows:
            validate(r['text'], r['entities'])
            self.assertEqual(len(r['words']), len(r['bio']))
            self.assertEqual(r['split'], groups.setdefault(r['group'], r['split']))
            self.assertEqual(set(decode(r['bio'], r['offsets'])), {tuple(e[:3]) for e in r['entities']})

    def test_invalid_spans(self):
        with self.assertRaises(AssertionError):
            validate('abcd', [(0, 3, 'ИМЯ', 'abc'), (2, 4, 'ИМЯ', 'cd')])
        with self.assertRaises(AssertionError):
            validate('abc', [(0, 4, 'ИМЯ', 'abc')])

    def test_alignment(self):
        self.assertEqual(align(['B-ИМЯ', 'O'], [None, 0, 0, 1, None, None]), [-100, 1, -100, 0, -100, -100])

    def test_metrics(self):
        row = {'entities': [(0, 1, 'ИМЯ', 'a'), (2, 3, 'ИМЯ', 'b')]}
        tp, fp, fn = counts(row, [(0, 1, 'ИМЯ'), (2, 4, 'ИМЯ')])['ИМЯ']
        self.assertEqual((tp, fp, fn), (1, 1, 1))
        self.assertEqual(scores(tp, fp, fn)['f1'], 0.5)

    def test_mask(self):
        self.assertEqual(mask('код УЧ-123456 верен', [(4, 13, 'ИДЕНТИФИКАТОР'), (7, 13, 'ДАТА')]),
                         'код [ПДН] верен')

