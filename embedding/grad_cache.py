"""Backpropagate one contrastive loss through a batch of cached embeddings."""


def cache_chunks(forward, texts, limit, size, device):
    import torch

    chunks = []
    with torch.no_grad():
        for start in range(0, len(texts), size):
            batch = texts[start : start + size]
            cpu_state = torch.get_rng_state()
            gpu_state = torch.cuda.get_rng_state(device) if device else None
            output = forward(batch, limit)
            chunks.append(
                (batch, cpu_state, gpu_state, output.requires_grad_())
            )
    return chunks


def replay_chunks(forward, chunks, limit, device):
    import torch

    devices = [device] if device else []
    for batch, cpu_state, gpu_state, cached in chunks:
        with torch.random.fork_rng(devices=devices):
            torch.set_rng_state(cpu_state)
            if device:
                torch.cuda.set_rng_state(gpu_state, device)
            output = forward(batch, limit)
        output.backward(cached.grad)


def cached_backward(encoder, queries, documents, config, objective):
    """Differentiate across all queries and documents before replaying."""
    import torch

    device = torch.device(encoder.device)
    cuda = device if device.type == "cuda" else None
    size = config["microbatch_size"]
    query_limit = config["query_tokens"]
    doc_limit = config["document_tokens"]
    query_chunks = cache_chunks(
        encoder.forward, queries, query_limit, size, cuda
    )
    doc_chunks = cache_chunks(
        encoder.forward, documents, doc_limit, size, cuda
    )
    loss = objective(
        torch.cat([chunk[-1] for chunk in query_chunks]),
        torch.cat([chunk[-1] for chunk in doc_chunks]),
    )
    loss.backward()
    replay_chunks(encoder.forward, query_chunks, query_limit, cuda)
    replay_chunks(encoder.forward, doc_chunks, doc_limit, cuda)
    return loss.detach()
