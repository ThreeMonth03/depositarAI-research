"""Read the settings of the question reader."""

import tomllib
from pathlib import Path

HERE = Path(__file__).parent
SPEC = HERE / "reader.toml"
READER = tomllib.loads(SPEC.read_text(encoding="utf-8"))
BASE = READER["base"]
LORA = READER["lora"]
TRAINING = READER["training"]
