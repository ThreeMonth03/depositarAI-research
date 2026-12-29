---
license: apache-2.0
base_model: google/embeddinggemma-2
base_model_relation: finetune
library_name: sentence-transformers
language:
  - zh
  - en
  - ja
  - nl
pipeline_tag: sentence-similarity
tags:
  - sentence-transformers
  - feature-extraction
  - gguf
  - dataset-search
  - open-data
  - ckan
datasets:
  - mpkato/ntcir_data_search
  - castorini/mr-tydi
  - apple/mkqa
  - sentence-transformers/natural-questions
---

# Embedding model for a dataset search

This model turns a question and the description of a dataset into two lists of 768 numbers. The closer
they are, the better the dataset fits the question. So a data catalog can find a dataset although its
description uses other words than the question.

It is the text part of EmbeddingGemma 2 from Google, with 270 million parameters, trained further with
14,514 pairs of a search query and a text. Most texts are records of open data portals in Chinese, English,
Japanese and Dutch. We made it for [depositar AI](https://github.com/ThreeMonth03/depositarAI), a search
assistant for a public catalog of research data.

## Use it

```sh
pip install "sentence-transformers>=6.1" pillow torchvision
```

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "ThreeMonth03/depositarai-dataset-search-embeddinggemma-2"
)
query = model.encode("task: search result | query: 臺北市的空氣品質")
records = model.encode(
    [
        "title: 臺北市空氣品質監測站每小時測值 | text: 各監測站的 PM2.5 與臭氧濃度",
        "title: Bus stops in Taipei | text: Names and coordinates of all bus stops",
    ]
)
print(model.similarity(query, records))  # tensor([[0.6970, 0.4067]])
```

The words before the question and the record belong to the model, so keep them. Write `title: none` if
a record has no title. The two extra packages are for pictures, which this model can't read, but the
library asks for them.

The model runs without a graphics card. For [llama.cpp](https://github.com/ggml-org/llama.cpp) there
is a file of 0.3 GB with 8 bits for each weight. Start `llama-server` with
`--embedding --pooling mean`.

## Results

The number is nDCG@10 × 100: 100 means that the best datasets stand at the top in the best order. The
range in brackets holds the true gain with 95% confidence.

| Questions | Base model | This model | Gain |
| --- | ---: | ---: | ---: |
| Our test, 299 questions, scored once | 67.8 | **72.0** | +4.1 [1.8, 6.4] |
| – Traditional Chinese, 199 | 63.9 | **68.2** | +4.3 |
| – English, 48 | 79.2 | 79.5 | +0.3 |
| – Japanese, 30 | 77.9 | **82.6** | +4.7 |
| Public test [NTCIR-16 Data Search 2](https://huggingface.co/datasets/mpkato/ntcir_data_search), 104 questions | 42.3 | **50.5** | +8.3 [4.2, 12.2] |

These are means of three trainings, each with 8 bits. The published file is the first of them.

**Try it yourself.** The [public test](https://github.com/ThreeMonth03/depositarAI-research/blob/main/embedding/bv5/MODEL_CARD.md#check-it-yourself)
needs only public files, no account and no graphics card.

## Limits

- **English is unclear.** Our 48 English questions gain almost nothing. The 43 of the public test gain
  7.7 points.
- **No person graded our test.** Two language models wrote and graded its questions. People graded the
  public test.
- **Nearly identical records** still confuse it, such as the same report for another county or year.
- **Dutch** is in the training, but we haven't tested it. We haven't tested other catalogs either.
- **The gain is for the search by meaning alone.** Whether a whole search gets better, together with a
  search by words and a second sorting, is a
  [separate question](https://github.com/ThreeMonth03/depositarAI/issues/698).
- It can't read pictures or sound. The base model can.

## Training data and licence

The weights are under [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0), like the base model.
Please keep the file `NOTICE` with them. It names the base model, our changes and the sources.

The pairs come from the open data portals of Taiwan, Japan, the Netherlands and the United States, from
DataCite and NTCIR-16, and from questions about Wikipedia (DRCD, Mr. TyDi, MKQA and Natural Questions).
[All pairs are public](https://github.com/ThreeMonth03/depositarAI-research/releases/tag/b-v5).
The Wikipedia texts have a share-alike licence. We
[explain](https://github.com/ThreeMonth03/depositarAI-research/blob/main/docs/WEIGHTS.md) why the
weights still have a licence of their own.

More details: [model card](https://github.com/ThreeMonth03/depositarAI-research/blob/main/embedding/bv5/MODEL_CARD.md),
[data card](https://github.com/ThreeMonth03/depositarAI-research/blob/main/embedding/bv5/DATA_CARD.md)
and [report](https://github.com/ThreeMonth03/depositarAI-research/blob/main/reports/embedding-second-round.md).

## Cite

```bibtex
@misc{depositarai-dataset-search,
  author = {Chang, Chun-Shih},
  title  = {depositarai-dataset-search-embeddinggemma-2},
  year   = {2026},
  url    = {https://huggingface.co/ThreeMonth03/depositarai-dataset-search-embeddinggemma-2}
}
```

Please cite [EmbeddingGemma 2](https://arxiv.org/abs/2610.37364) as well.
