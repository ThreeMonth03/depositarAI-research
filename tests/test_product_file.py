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
            write_tensors_to_file=lambda: None,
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
        return self.files.files["output"]

    def test_the_copy_has_our_tensors_and_the_metadata_of_the_product(self):
        copy = self.run_program()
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

    def test_a_changed_tensor_or_a_lost_setting_is_an_error(self):
        for fault in ("changed", "lost"):
            with self.subTest(fault=fault):
                setattr(self.files, fault, True)
                with (
                    patch.object(sys, "stderr"),
                    self.assertRaises(SystemExit),
                ):
                    self.run_program()
                setattr(self.files, fault, False)


if __name__ == "__main__":
    unittest.main()
