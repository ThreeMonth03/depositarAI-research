"""Give the 8-bit file of a model the metadata of the product's own file.

The converter of a checkpoint doesn't know the languages, the tags and the
chat template that the file of the product has. The tensors stay byte for
byte.
"""

import argparse
import sys
from pathlib import Path
from typing import Any

TAGS = [
    "embedding",
    "feature-extraction",
    "sentence-transformers",
    "sentence-similarity",
]
CHAT = "tokenizer.chat_template"


def tensors(reader: Any):
    return [
        (t.name, tuple(map(int, t.shape)), t.tensor_type, t.data.tobytes())
        for t in reader.tensors
    ]


def differences(product: Any, copy: Any):
    """Return the settings of the model or its tokenizer that differ."""
    return [
        key
        for key, field in product.fields.items()
        if key.startswith(("tokenizer.", "gemma-embedding2."))
        and (
            key not in copy.fields
            or field.contents() != copy.fields[key].contents()
        )
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("llama_source", type=Path)
    parser.add_argument("export", type=Path, help="8-bit file of the model")
    parser.add_argument("product", type=Path, help="file of the product")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = args.llama_source.resolve(strict=True)
    sys.path.insert(0, str(source / "gguf-py"))

    # It comes with the llama.cpp checkout.
    from gguf import (  # pyright: ignore[reportMissingImports]
        GGUFReader,
        GGUFValueType,
        GGUFWriter,
    )

    export, product = GGUFReader(args.export), GGUFReader(args.product)
    writer = GGUFWriter(
        args.output,
        export.fields["general.architecture"].contents(),
        endianess=export.endianess,
    )
    writer.add_languages(product.fields["general.languages"].contents())
    writer.add_tags(TAGS)
    for key, field in export.fields.items():
        if key == "general.architecture" or key.startswith("GGUF."):
            continue
        kind = field.types[0]
        sub = field.types[-1] if kind == GGUFValueType.ARRAY else None
        writer.add_key_value(key, field.contents(), kind, sub_type=sub)
    writer.add_chat_template(product.fields[CHAT].contents())
    for tensor in export.tensors:
        writer.add_tensor(
            tensor.name,
            tensor.data,
            raw_shape=tensor.data.shape,
            raw_dtype=tensor.tensor_type,
        )
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    copy = GGUFReader(args.output)
    if tensors(export) != tensors(copy):
        parser.error("the tensors of the copy differ")
    if keys := differences(product, copy):
        parser.error(f"not the settings of the product: {', '.join(keys)}")


if __name__ == "__main__":
    main()
