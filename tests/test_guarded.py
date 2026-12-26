import unittest

import numpy as np

from src.api.guarded import decisions, valid_signal


class GuardedTests(unittest.TestCase):
    def test_fixed_bands_and_guard(self):
        scores = np.array([.255, .256, .549, .55, .774, .775])
        events = np.zeros((6, 3))
        events[:, 1:] = 10
        events[2:4, 0] = 1.25
        labels, cues = decisions(scores, events)
        self.assertEqual(list(labels), ["below_threshold", "uncertain", "uncertain",
                                        "SLD", "uncertain", "SLD"])
        self.assertEqual(list(cues), [False, False, False, True, False, False])
        scores[1] = np.nan
        with self.assertRaises(ValueError):
            decisions(scores, events)

    def test_signal_guard(self):
        t = np.arange(64000) / 16000
        tone = np.sin(2 * np.pi * 320 * t)
        for x in (tone, np.zeros_like(t), np.ones_like(t), t[:40]):
            self.assertFalse(valid_signal(x))
        self.assertTrue(valid_signal(tone + np.sin(2 * np.pi * 740 * t)))
