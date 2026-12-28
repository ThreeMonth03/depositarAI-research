"""Exercise the conversion hook with a stand-in converter."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from embedding import export


class ConversionTests(unittest.TestCase):
    def test_projection_and_name(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        model = SimpleNamespace(tensor_force_quant=Mock(return_value="other"))
        modules = {
            "conversion.gemma": SimpleNamespace(EmbeddingGemma2Model=model),
            "gguf": SimpleNamespace(
                GGMLQuantizationType=SimpleNamespace(BF16="bf16")
            ),
        }
        args = [
            "export",
            str(root),
            str(root / "fit"),
            str(root / "out"),
            "--name",
            "fixed",
        ]
        with (
            patch.dict(sys.modules, modules),
            patch.object(sys, "path", sys.path.copy()),
            patch.object(sys, "argv", args),
            patch.object(export.runpy, "run_path"),
        ):
            export.main()
            self.assertEqual(
                sys.argv[1:],
                [
                    str(root / "fit"),
                    "--outtype",
                    "f32",
                    "--model-name",
                    "fixed",
                    "--outfile",
                    str(root / "out"),
                ],
            )
            force = model.tensor_force_quant
            self.assertEqual(
                force(None, "raw", "per_layer_model_proj.weight", 0, 2), "bf16"
            )
            self.assertEqual(force(None, "raw", "other", 0, 2), "other")
