"""Use the product adapters with isolated loopback Ollama instances."""

from dataclasses import replace
import json
from ipaddress import IPv4Address
from pathlib import Path
import subprocess
from urllib.parse import urlsplit

PRODUCT_REVISION = "7e661f7c7dcc5447d1b9abbbaab424aa790db4af"
REVIEW_MODELS = {
    "gpt-oss:20b": (
        "17052f91a42e97930aa6e28a6c6c06a983e6a58dbb00434885a0cf5313e376f7"
    ),
    "gemma3:4b-it-q4_K_M": (
        "68ceab7e468a31c988b44d5a4984a0e21f58c4f7158c6ce29c1804babac38df7"
    ),
}


def verify_product(expected_revision=PRODUCT_REVISION):
    import search

    root = Path(search.__file__).resolve().parents[1]
    revision = subprocess.check_output(
        ["git", "-C", root, "rev-parse", "HEAD"],
        text=True,
    ).strip()
    changes = subprocess.check_output(
        ["git", "-C", root, "status", "--porcelain", "--", "search"],
        text=True,
    )
    if revision != expected_revision or changes:
        raise ValueError("the experiment requires its pinned product checkout")


def loopback(url):
    parsed = urlsplit(url)
    host = str(IPv4Address(0x7F000001))
    if (
        parsed.scheme != "http"
        or parsed.hostname != host
        or not parsed.port
        or parsed.port in (11434, 11435)
        or url != f"http://{host}:{parsed.port}"
    ):
        raise ValueError("use a dedicated, numeric loopback Ollama origin")
    return url


class ScopeTransport:
    """Preserve the product schema and seed on an experiment-only origin."""

    def __init__(self, origin, *, gpu=False):
        from search.model_policy import OLLAMA_BASE_URL
        from search.transport.http import UrllibTransport

        self.isolated_origin = loopback(origin)
        self.gpu = gpu
        self.product = OLLAMA_BASE_URL
        self.http = UrllibTransport()

    def send(self, request, *, timeout, max_bytes):
        url = self.isolated_origin + request.url.removeprefix(self.product)
        request_body = request.body
        if request_body is not None:
            payload = json.loads(request_body)
            payload["options"]["num_thread"] = 8 if self.gpu else 4
            if not self.gpu:
                payload["options"]["num_gpu"] = 0
            payload["keep_alive"] = -1
            request_body = json.dumps(payload, ensure_ascii=False).encode()
        response = self.http.send(
            replace(request, url=url, body=request_body),
            timeout=timeout,
            max_bytes=max_bytes,
        )
        if response.url != url:
            raise ValueError("unexpected model origin")
        return replace(
            response, url=self.product + url.removeprefix(self.isolated_origin)
        )


def classifier(origin, *, gpu=False):
    from search.scope import OllamaScopeClassifier

    return OllamaScopeClassifier(transport=ScopeTransport(origin, gpu=gpu))


def json_request(origin, path, payload=None, timeout=90):
    from search.catalog.embedding import json_request as request
    from search.transport.http import UrllibTransport

    return request(
        UrllibTransport(),
        loopback(origin) + "/" + path,
        payload,
        timeout=timeout,
    )


def review_model(origin, model):
    inventory = json_request(origin, "api/tags")
    digests = [
        item["digest"] for item in inventory["models"] if item["name"] == model
    ]
    if digests != [REVIEW_MODELS[model]]:
        raise ValueError("reviewer model digest mismatch")


def embed(origin, queries, *, manifest):
    from search.catalog import embedding
    from search.catalog.query import normalize_query

    embedding.verify_model(json_request(origin, "api/tags"), manifest)
    prompts = [
        embedding.QUERY_PREFIX + normalize_query(query) for query in queries
    ]
    inputs = list(dict.fromkeys(prompts))
    request = embedding.request_payload(inputs, truncate=False)
    request["options"]["num_thread"] = 2
    result = json_request(origin, "api/embed", {**request, "keep_alive": "5m"})
    by_prompt = dict(
        zip(inputs, embedding.decode(result, len(inputs)), strict=True)
    )
    return [by_prompt[prompt] for prompt in prompts]
