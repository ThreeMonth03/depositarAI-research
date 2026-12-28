"""Copy metadata between files of a stand-in for the GGUF library."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from embedding import product_file

STRING, ARRAY = "string", "array"


def field(value: Any, *types: Any):
    return SimpleNamespace(
        contents=lambda: value, types=list(types) or [STRING]
    )


class Files:
    """Keep the metadata and the tensors of each file."""

    def __init__(self, export: Any, product: Any):
        self.files = {"export": export, "product": product}
        self.lost = self.changed = False

    def reader(self, path: Path):
        return self.files[path.name]

    def writer(self, path: Path, architecture: str, endianess: str):
        fields = {"general.architecture": field(architecture)}
        copy = SimpleNamespace(
            fields=fields, tensors=[], endianess=endianess, arrays={}
        )

        def add(key: str, value: Any, _kind: str, sub_type: Any = None):
            fields[key] = field(value)
            copy.arrays[key] = sub_type

        def add_tensor(name: str, data: Any, raw_shape: Any, raw_dtype: str):
            data = memoryview(b"other") if self.changed else data
            copy.tensors.append(tensor(name, raw_dtype, bytes(data)))
            self.shape = raw_shape

        def add_chat_template(text: str):
            if not self.lost:
                fields[product_file.CHAT] = field(text)

        self.files[path.name] = copy
        return SimpleNamespace(
            add_languages=lambda value: add("general.languages", value, ARRAY),
            add_tags=lambda value: add("general.tags", value, ARRAY),
            add_key_value=add,
            add_chat_template=add_chat_template,
            add_tensor=add_tensor,
            write_header_to_file=lambda: None,
            write_kv_data_to_file=lambda: None,
            write_tensors_to_file=lambda: path.write_bytes(b"copy"),
            close=lambda: None,
        )


class Bytes(bytes):
    shape = (5,)

    def tobytes(self):
        return bytes(self)


def tensor(name: str, kind: str, data: bytes):
    return SimpleNamespace(
        name=name, shape=(5,), tensor_type=kind, data=Bytes(data)
    )


class ProductFileTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.files = Files(
            SimpleNamespace(
                fields={
                    "GGUF.version": field(3),
                    "general.languages": field(["fr"]),
                    "general.tags": field(["old"]),
                    "general.architecture": field("gemma"),
                    "general.name": field("ours"),
                    "tokenizer.tokens": field(["a", "b"], ARRAY, STRING),
                },
                tensors=[tensor("weight", "q8_0", b"12345")],
                endianess="little",
            ),
            SimpleNamespace(
                fields={
                    "general.name": field("theirs"),
                    "general.languages": field(["zh", "en"]),
                    "tokenizer.tokens": field(["a", "b"]),
                    "tokenizer.chat_template": field("{{ text }}"),
                },
                tensors=[tensor("weight", "q8_0", b"54321")],
                endianess="little",
            ),
        )

    def run_program(self):
        library = SimpleNamespace(
            GGUFReader=self.files.reader,
            GGUFWriter=self.files.writer,
            GGUFValueType=SimpleNamespace(ARRAY=ARRAY),
        )
        names = ("export", "product", "output")
        args = [self.root, *(self.root / name for name in names)]
        with (
            patch.dict(sys.modules, {"gguf": library}),
            patch.object(sys, "path", sys.path.copy()),
            patch.object(sys, "argv", ["product_file", *map(str, args)]),
        ):
            product_file.main()
        return self.files.files["output.part"]

    def test_the_copy_has_our_tensors_and_the_metadata_of_the_product(self):
        copy = self.run_program()
        self.assertTrue((self.root / "output").is_file())
        self.assertFalse((self.root / "output.part").exists())
        self.assertEqual(
            {key: value.contents() for key, value in copy.fields.items()},
            {
                "general.architecture": "gemma",
                "general.name": "ours",
                "general.languages": ["zh", "en"],
                "general.tags": product_file.TAGS,
                "tokenizer.tokens": ["a", "b"],
                "tokenizer.chat_template": "{{ text }}",
            },
        )
        self.assertEqual(copy.arrays["tokenizer.tokens"], STRING)
        self.assertIsNone(copy.arrays["general.name"])
        self.assertEqual(copy.tensors[0].data, b"12345")
        self.assertEqual(self.files.shape, (5,))

    def refused(self):
        with patch.object(sys, "stderr"), self.assertRaises(SystemExit):
            self.run_program()

    def test_an_error_leaves_the_earlier_file(self):
        output = self.root / "output"
        output.write_bytes(b"earlier")
        for fault in ("changed", "lost"):
            with self.subTest(fault=fault):
                setattr(self.files, fault, True)
                self.refused()
                setattr(self.files, fault, False)
                self.assertEqual(output.read_bytes(), b"earlier")

    def test_the_tensors_must_fit_the_product(self):
        ours = self.files.files["export"].tensors
        wide = tensor("weight", "q8_0", b"12345")
        wide.shape = (1, 5)
        for case, other in {
            "one more": [*ours, tensor("extra", "q8_0", b"12345")],
            "name": [tensor("other", "q8_0", b"12345")],
            "type": [tensor("weight", "f32", b"12345")],
            "shape": [wide],
        }.items():
            with self.subTest(case=case):
                self.files.files["export"].tensors = other
                self.refused()
                self.assertEqual(list(self.root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
