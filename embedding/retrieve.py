"""Produce isolated GGUF vectors for a private Phase 2 input list."""

import argparse
import gzip
import json
import os
import socket
import statistics
import subprocess
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import URLError

from embedding.artifacts import (
    private_directory,
    private_file,
    sha256,
    write_jsonl,
)

CONTEXT = 2048
DIMENSIONS = 768


def wait_for_cpu_window():
    told = False
    while (now := datetime.now(timezone.utc)).hour == 20 and now.minute < 45:
        if not told:
            print("waiting until 20:45 UTC, for the product's nightly work")
            told = True
        time.sleep(15)


def verify_host(device):
    if device == "cpu":
        if {name for _, name in socket.if_nameindex()} != {"lo"}:
            raise ValueError(
                "run CPU embedding without a network, in a loopback-only "
                "namespace. README.md has the command with unshare"
            )
        if os.nice(0) != 19 or len(os.sched_getaffinity(0)) > 8:
            raise ValueError(
                "run CPU embedding at nice 19 with at most 8 CPUs"
            )
        wait_for_cpu_window()


class LlamaEncoder:
    """Use the local llama.cpp embedding endpoint with explicit token IDs."""

    def __init__(self, args, log):
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(args.tokenizer))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(CONTEXT)
        self.opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({})
        )
        self.url = f"http://localhost:{args.port}/"
        self.log = log.name
        self.process = subprocess.Popen(
            llama_command(args),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            self.wait_ready()
        except (RuntimeError, OSError):
            self.close()
            raise

    def wait_ready(self):
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                break
            try:
                if self.request("health")["status"] == "ok":
                    return
            except URLError:
                time.sleep(0.5)
        raise RuntimeError(f"the server didn't start. See {self.log}")

    def request(self, path, payload=None):
        request = urllib.request.Request(
            self.url + path,
            None if payload is None else json.dumps(payload).encode(),
            {"Content-Type": "application/json"},
        )
        with self.opener.open(request, timeout=240) as response:
            return json.load(response)

    def batch(self, sequences):
        import numpy as np

        rows = self.request(
            "v1/embeddings", {"input": sequences, "encoding_format": "float"}
        )["data"]
        rows.sort(key=lambda row: row["index"])
        if [row["index"] for row in rows] != list(range(len(sequences))):
            raise ValueError("embedding response has misaligned indices")
        result = np.asarray(
            [row["embedding"] for row in rows], dtype=np.float32
        )
        norm = np.linalg.norm(result, axis=1, keepdims=True)
        if result.shape != (len(rows), DIMENSIONS) or not (
            np.isfinite(norm).all() and (norm > 0).all()
        ):
            raise ValueError("invalid embedding response")
        return result / norm

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()


def llama_command(args):
    cpu = args.device == "cpu"
    threads = len(os.sched_getaffinity(0)) if cpu else 4
    return [
        *args.server,
        "--model",
        str(args.weights),
        "--device",
        "none" if cpu else "CUDA0",
        "--n-gpu-layers",
        "0" if cpu else "99",
        "--threads",
        str(threads),
        "--threads-batch",
        str(threads),
        "--threads-http",
        "1",
        "--embedding",
        "--pooling",
        "mean",
        "--parallel",
        str(args.batch),
        "--ctx-size",
        str(CONTEXT * args.batch),
        "--batch-size",
        str(CONTEXT * min(args.batch, 4)),
        "--ubatch-size",
        str(CONTEXT * min(args.batch, 4)),
        "--no-webui",
        "--host",
        "localhost",
        "--port",
        str(args.port),
    ]


def read_texts(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(private_file(path), "rt", encoding="utf-8") as stream:
        texts = json.load(stream)
    if (
        not isinstance(texts, list)
        or not texts
        or not all(map(is_text, texts))
    ):
        raise ValueError("expected a nonempty JSON list of prompted strings")
    return texts


def is_text(value):
    return isinstance(value, str) and bool(value.strip())


def token_order(model, texts):
    """Tokenize and return stable length order for embedding batches."""
    sequences = [row.ids for row in model.tokenizer.encode_batch(texts)]
    order = sorted(range(len(texts)), key=lambda index: len(sequences[index]))
    return sequences, order


def vectorize(model, texts, args):
    import numpy as np

    sequences, order = token_order(model, texts)
    durations = []
    if args.query_latency:
        for index in order[:5]:
            model.batch([sequences[index]])
    temporary = args.output.with_suffix(".tmp")
    start = time.monotonic()
    vectors = np.lib.format.open_memmap(
        temporary, mode="w+", dtype=np.float32, shape=(len(texts), DIMENSIONS)
    )
    for begin in range(0, len(order), args.batch):
        if args.device == "cpu":
            wait_for_cpu_window()
        indices = order[begin : begin + args.batch]
        batch_start = time.perf_counter()
        vectors[indices] = model.batch([sequences[index] for index in indices])
        if args.query_latency:
            durations.append((time.perf_counter() - batch_start) * 1000)
        if begin % (args.batch * 50) == 0:
            print(f"{begin + len(indices)}/{len(texts)}", flush=True)
    vectors.flush()
    del vectors
    temporary.replace(args.output)
    print(
        f"{len(texts)} vectors in {time.monotonic() - start:.1f}s", flush=True
    )
    return (
        {"query_p50_ms": statistics.median(durations)}
        if args.query_latency
        else {}
    )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=("cpu", "gpu"))
    parser.add_argument("inputs", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument(
        "--query-latency",
        action="store_true",
        help="record warm single-query p50 for pretokenized CPU requests",
    )
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--server", nargs="+", required=True)
    args = parser.parse_args()
    if args.query_latency and (args.device != "cpu" or args.batch != 1):
        parser.error("query latency requires CPU and batch size 1")
    verify_host(args.device)
    private_directory(args.output.parent)
    if not (1 <= args.batch <= 32) or args.output.exists():
        raise ValueError("use a fresh output path and batch size from 1 to 32")
    texts = read_texts(args.inputs)
    with args.output.with_suffix(".log").open("w", encoding="utf-8") as log:
        model = LlamaEncoder(args, log)
        try:
            timing = vectorize(model, texts, args)
        finally:
            model.close()
    write_jsonl(
        args.output.with_suffix(".receipt.jsonl"),
        [
            {
                "device": args.device,
                "format": "q8_0",
                "batch": args.batch,
                "inputs_sha256": sha256(args.inputs),
                "weights_sha256": sha256(args.weights),
                "vocabulary_sha256": sha256(args.tokenizer),
                "vectors_sha256": sha256(args.output),
                "rows": len(texts),
                **timing,
            }
        ],
    )


if __name__ == "__main__":
    main()
