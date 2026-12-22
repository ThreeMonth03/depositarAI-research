SHELL := bash
.SHELLFLAGS := -eu -o pipefail -c
RUN := uv run --frozen --group checks --group cpu --group data

.PHONY: format lint types test coverage audit

format:
	$(RUN) ruff check --fix .
	$(RUN) ruff format .

lint:
	uv lock --check
	$(RUN) ruff check --no-cache .
	$(RUN) ruff format --check --no-cache .
	git ls-files -z -- '*.py' | xargs -0 -r $(RUN) vulture --min-confidence 100
	PYTHONPATH=. $(RUN) lint-imports --no-cache
	git ls-files -z -- '*.sh' '*.bash' | xargs -0 -r shellcheck -x -P SCRIPTDIR -P .
	actionlint -color=false
	git ls-files -z -- '*.yaml' '*.yml' | xargs -0 -r $(RUN) yamllint --strict -c .yamllint.yml

types:
	$(RUN) basedpyright --threads 1

test:
	$(RUN) coverage run -m unittest discover -s tests
	$(RUN) coverage combine --quiet
	$(RUN) coverage report

# At least 80% of the changed lines must run in a test, as in the product.
coverage:
	$(RUN) coverage xml --quiet -o cobertura.xml
	$(RUN) diff-cover cobertura.xml --compare-branch "$${BASE_SHA:?}" --fail-under 80

audit:
	osv-scanner scan source --no-resolve --verbosity error --lockfile=uv.lock
