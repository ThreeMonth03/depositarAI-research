"""Check pooling, truncation and order with a tiny random transformer."""

import unittest

import numpy as np
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import BertConfig, BertModel, PreTrainedTokenizerFast

from embedding.encode import encode
from embedding.model import Encoder

WORDS = ("<pad>", "<start>", "<end>", "one", "two", "three", "four", "five")


def tiny_encoder():
    vocabulary = {word: index for index, word in enumerate(WORDS)}
    tokenizer = Tokenizer(models.WordLevel(vocabulary, unk_token="<pad>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="<start> $A <end>",
        special_tokens=[("<start>", 1), ("<end>", 2)],
    )
    torch.manual_seed(0)
    config = BertConfig(
        vocab_size=len(WORDS),
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=16,
    )
    encoder = object.__new__(Encoder)
    encoder.tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="<pad>"
    )
    encoder.model = BertModel(config, add_pooling_layer=False).eval()
    encoder.device = "cpu"
    return encoder


class EncoderTests(unittest.TestCase):
    def setUp(self):
        self.encoder = tiny_encoder()

    def expected(self, *tokens):
        """Average the states of exactly these tokens, without padding."""
        ids = torch.tensor([[WORDS.index(token) for token in tokens]])
        with torch.inference_mode():
            states = self.encoder.model(input_ids=ids).last_hidden_state[0]
        mean = states.mean(0)
        return (mean / mean.norm()).numpy()

    def test_vector_is_the_mean_of_all_tokens_without_padding(self):
        long, short = self.encoder.encode(["one two three four", "five"], 9)
        np.testing.assert_allclose(
            short, self.expected("<start>", "five", "<end>"), atol=1e-6
        )
        np.testing.assert_allclose(
            long,
            self.expected("<start>", "one", "two", "three", "four", "<end>"),
            atol=1e-6,
        )
        self.assertAlmostEqual(float(np.linalg.norm(long)), 1, places=6)

    def test_limit_counts_the_special_tokens_and_none_keeps_all(self):
        text = "one two three four five"
        (cut,) = self.encoder.encode([text], 4)
        np.testing.assert_allclose(
            cut, self.expected("<start>", "one", "two", "<end>"), atol=1e-6
        )
        (full,) = self.encoder.encode([text], None)
        np.testing.assert_allclose(
            full, self.expected("<start>", *text.split(), "<end>"), atol=1e-6
        )

    def test_vectors_keep_the_order_of_the_texts(self):
        texts = ["one two three", "four", "five one", "two"]
        vectors = encode(self.encoder, texts, 2)
        for text, vector in zip(texts, vectors, strict=True):
            np.testing.assert_allclose(
                vector,
                self.expected("<start>", *text.split(), "<end>"),
                atol=1e-6,
            )


if __name__ == "__main__":
    unittest.main()
