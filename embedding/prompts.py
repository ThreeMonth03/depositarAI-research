"""Build the texts that a model reads, with the functions of the product."""

from search.catalog.embedding import QUERY_PREFIX, document_text
from search.catalog.query import normalize_query


def query_prompt(query, template=None):
    """Clean the query as the product does. Other models have a template."""
    query = normalize_query(query)
    if template is None:
        return QUERY_PREFIX + query
    return template.replace("{query}", query)


def document_prompt(doc, template=None):
    if template is None:
        return document_text(doc["title"], doc["text"])
    before, after = template.split("{text}")
    return (
        before.replace("{title}", doc["title"])
        + doc["text"]
        + after.replace("{title}", doc["title"])
    )
