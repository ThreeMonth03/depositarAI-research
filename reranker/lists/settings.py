"""Read the settings of the lists and the prompts of the teacher."""

import tomllib
from pathlib import Path

HERE = Path(__file__).parent
SPEC = HERE / "lists.toml"
LISTS = tomllib.loads(SPEC.read_text(encoding="utf-8"))
TEACHER = LISTS["teacher"]
POOL = LISTS["pool"]
QUERIES = LISTS["queries"]
SPLITS = LISTS["splits"]
SEARCH = LISTS["search"]
GATE = LISTS["gate"]
# Each query has a form in both languages.
OTHER = {"zh": "en", "en": "zh"}
STYLES = tomllib.loads(
    (HERE / "prompts/styles.toml").read_text(encoding="utf-8")
)


def prompt(name):
    path = HERE / "prompts" / f"{name}.txt"
    return path.read_text(encoding="utf-8").rstrip("\n")
