import unittest

import numpy as np
import spacy

from data.normalize import MAX_WORDS, MIN_WORDS, cut_windows, flatten, normalize_texts


class FlattenTests(unittest.TestCase):
    def test_lowercases_and_strips_punctuation(self):
        self.assertEqual(flatten("Your ACCOUNT, is locked!"), "your account is locked")

    def test_expands_contractions(self):
        self.assertEqual(flatten("We can't wait"), "we can not wait")

    def test_removes_fillers_and_repeated_words(self):
        self.assertEqual(flatten("the um card card is uh frozen"), "the card is frozen")

    def test_strips_opening_greetings(self):
        self.assertEqual(flatten("Hello hi okay this is the bank"), "this is the bank")


class NormalizeTextsTests(unittest.TestCase):
    def test_removes_speaker_labels_and_marks_tagged_names(self):
        cleaned = normalize_texts(["Caller: My agent [PERSON_NAME] will call [PHONE_NUMBER] today."], spacy.blank("en"))[0]
        self.assertEqual(cleaned, "my agent name will call today")


class WindowTests(unittest.TestCase):
    def test_short_text_is_dropped(self):
        self.assertEqual(cut_windows(["word"] * (MIN_WORDS - 1), np.random.default_rng(0)), [])

    def test_windows_keep_every_word_within_size_limits(self):
        tokens = [str(i) for i in range(1000)]
        windows = cut_windows(tokens, np.random.default_rng(0))
        self.assertEqual([t for window in windows for t in window], tokens)
        for window in windows:
            self.assertTrue(MIN_WORDS <= len(window) <= MAX_WORDS)


if __name__ == "__main__":
    unittest.main()
