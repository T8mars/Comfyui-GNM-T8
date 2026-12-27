"""Portable unittest context cleanup, matching TestCase.enterContext on 3.11+."""
import unittest


class TestCase(unittest.TestCase):
    if not hasattr(unittest.TestCase, "enterContext"):
        def enterContext(self, cm):
            value = type(cm).__enter__(cm)
            self.addCleanup(type(cm).__exit__, cm, None, None, None)
            return value
