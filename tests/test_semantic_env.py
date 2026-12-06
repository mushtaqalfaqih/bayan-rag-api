import os
import unittest
from unittest import mock

from app.services.semantic import semantic_from_env


class SemanticEnvTestCase(unittest.TestCase):
    def test_blank_or_missing_variable_means_lexical_mode(self):
        with mock.patch.dict(os.environ, {"BAYAN_SEMANTIC_MODEL": "  "}):
            self.assertIsNone(semantic_from_env())
        with mock.patch.dict(os.environ):
            os.environ.pop("BAYAN_SEMANTIC_MODEL", None)
            self.assertIsNone(semantic_from_env())
