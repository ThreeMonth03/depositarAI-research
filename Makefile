.PHONY: lint test

lint:
	python3 -m ruff check --no-cache --extend-select C901 .
	python3 -m ruff format --check --no-cache .
	python3 -m vulture embedding reranker scripts tests tools --min-confidence 100

test:
	python3 -B -m unittest discover -s tests
