SHELL := bash
.SHELLFLAGS := -eu -o pipefail -c

.PHONY: lint lint-import-order audit-dependencies test

lint:
	python3 -m ruff check --no-cache .
	python3 -m ruff format --check --no-cache .
	git ls-files -z -- '*.py' | xargs -0 -r python3 -m vulture --min-confidence 100
	PYTHONPATH=. lint-imports .importlinter --no-cache
	git ls-files -z -- '*.sh' '*.bash' | xargs -0 -r shellcheck -x -P SCRIPTDIR -P .
	actionlint -color=false
	git ls-files -z -- '*.yaml' '*.yml' | xargs -0 -r yamllint --strict -c .yamllint.yml

lint-import-order:
	bash scripts/ci/check-import-order.sh

audit-dependencies:
	osv-scanner scan source --no-resolve --verbosity error \
	  --lockfile=requirements.txt:requirements-test.lock \
	  --lockfile=requirements.txt:requirements-arm-b.txt

test:
	python3 -B -m unittest discover -s tests
