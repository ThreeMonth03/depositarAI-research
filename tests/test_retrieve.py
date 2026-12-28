"""Check the messages of the program for 8-bit vectors."""

import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

from embedding.retrieve import LlamaEncoder, verify_host


class TestRetrieve(unittest.TestCase):
    def test_says_how_to_cut_the_network(self):
        cards = [(1, "lo"), (2, "eth0")]
        with patch("socket.if_nameindex", return_value=cards):
            with self.assertRaisesRegex(ValueError, "unshare"):
                verify_host("cpu")

    def test_names_the_log_of_a_server_that_did_not_start(self):
        args = Namespace(
            tokenizer=Path("tokenizer.json"),
            weights=Path("model.gguf"),
            server=["false"],
            device="gpu",
            batch=1,
            port=1,
        )
        with tempfile.NamedTemporaryFile("w", suffix=".log") as log:
            with patch("tokenizers.Tokenizer"):
                with self.assertRaisesRegex(RuntimeError, log.name):
                    LlamaEncoder(args, log)


if __name__ == "__main__":
    unittest.main()
