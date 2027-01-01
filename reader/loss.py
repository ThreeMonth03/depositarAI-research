"""Compute the loss of an answer, and nothing for the prompt before it."""

import torch


def explicit_masks(length, window, device):
    """Return what each place may read, for both kinds of layers.

    Transformers skips the prompt in the layers without own keys only if the
    masks are given as tables.
    """
    ones = torch.ones(length, length, dtype=torch.bool, device=device)
    whole = ones.tril()
    near = whole & ones.triu(1 - window)
    return {
        "full_attention": whole[None, None],
        "sliding_attention": near[None, None],
    }


def answer_loss(model, tokens, answer):
    """Return the mean loss of the last `answer` tokens of one text."""
    masks = explicit_masks(
        len(tokens), model.config.sliding_window, tokens.device
    )
    logits = model(
        input_ids=tokens[None],
        attention_mask=masks,
        logits_to_keep=answer + 1,
        use_cache=False,
    ).logits[0]
    return torch.nn.functional.cross_entropy(
        logits[-answer - 1 : -1].float(), tokens[-answer:]
    )
