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

In our test, it sorts datasets better than the base model for Chinese and Japanese questions. **For English
questions, there is no clear gain** ([results](#results)).

## Use it

The example ran with these versions on Python 3.12, without a graphics card:

```sh
pip install "sentence-transformers==6.3.0" "transformers==5.27.1" "torch==2.15.0" \
  "torchvision==0.29.2" "pillow==13.0.0"
```

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "ThreeMonth03/depositarai-dataset-search-embeddinggemma-2"
)


def text(record):
    """Put a record of CKAN into the form of the training."""
    title = record.get("title") or "none"
    return f"title: {title} | text: {record.get('notes') or ''}"


records = [
    {
        "title": "臺北市空氣品質監測站每小時測值",
        "notes": "各監測站的 PM2.5 與臭氧濃度",
    },
    {
        "title": "Bus stops in Taipei",
        "notes": "Names and coordinates of all bus stops",
    },
]
question = model.encode("task: search result | query: 臺北市的空氣品質")
vectors = model.encode([text(record) for record in records])
print(model.similarity(question, vectors))
```

It prints how well each record fits the question. The first record has to win:

```text
tensor([[0.6970, 0.4067]])
```

sentence-transformers 6.1.0 gives the same numbers. In half precision or in llama.cpp, each one can differ
by up to 0.002. We saw 0.0010.

**Don't use `encode_document()` for records with a title.** It writes `title: none | text: ` before
every text. Your title then counts as a part of the text, and the numbers change: 0.7483 and 0.4360 here.
We haven't measured what this costs in a search. `encode_query()` is fine. It adds just the words that
stand before the question above.

### With llama.cpp

This file has 8 bits for each weight and 0.3 GB. Download it, start
[llama.cpp](https://github.com/ggml-org/llama.cpp), and leave it running:

```sh
pip install huggingface_hub
hf download ThreeMonth03/depositarai-dataset-search-embeddinggemma-2 \
  depositarai-dataset-search-embeddinggemma-2-Q8_0.gguf --local-dir search
```

```sh
llama-server -m search/depositarai-dataset-search-embeddinggemma-2-Q8_0.gguf \
  --port 8081 --embedding --pooling mean -c 2048 -ub 2048
```

**Keep `-ub 2048`.** Without it, the server refuses every text of more than 512 tokens. With it, the limit is
2,048 tokens, as in our tests. `--pooling mean` also stands in the file itself.

```python
import json
from urllib.request import Request, urlopen

texts = [
    "task: search result | query: 臺北市的空氣品質",
    "title: 臺北市空氣品質監測站每小時測值 | text: 各監測站的 PM2.5 與臭氧濃度",
    "title: Bus stops in Taipei | text: Names and coordinates of all bus stops",
]
request = Request(
    "http://localhost:8081/v1/embeddings",
    json.dumps({"input": texts}).encode(),
    {"Content-Type": "application/json"},
)
with urlopen(request) as response:
    question, *records = [
        row["embedding"] for row in json.load(response)["data"]
    ]
# The server gives each list the length 1. So this sum is the similarity.
for record in records:
    print(f"{sum(a * b for a, b in zip(question, record)):.4f}")
```

```text
0.6971
0.4071
```

## Index a catalog

1. **Take `title` and `notes`** from each record, as above. The titles and the notes stay as they are.
   In our tests, the text also had the publisher, the tags, and the names and descriptions of the files.
   We haven't measured title and notes alone.
2. **Cut long texts into parts** of about 800 characters, and write the title before each part. A dataset
   counts with its best part. The training read at most 384 tokens of a text.
3. **Encode the whole catalog again when you change the model.** The numbers of two models can't be
   compared, also not with those of the base model. Use the same file for the records and the questions.

## Results

The score is nDCG@10 × 100: 100 means that the best datasets stand at the top in the best order. We
trained the model three times. The published files come from the first training.

| Questions | Number | Base model | Mean of three trainings | Gain | The published model |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Our test** | 299 | 67.82 | **71.96** | +4.14 [1.84, 6.38] | 72.50 |
| – Traditional Chinese | 199 | 63.91 | **68.20** | +4.29 | 69.57 |
| – English | 48 | 79.22 | 79.47 | +0.25 | 76.92 |
| – Japanese | 30 | 77.94 | **82.61** | +4.67 | 85.81 |
| – Chinese mixed with another language | 22 | 64.47 | **75.02** | +10.55 | 71.18 |
| **Public test**, [NTCIR-16 Data Search 2](https://huggingface.co/datasets/mpkato/ntcir_data_search) | 104 | 42.27 | **50.53** | +8.25 [4.20, 12.20] | 51.35 |
| – English | 43 | 40.49 | 48.14 | +7.65 | 49.81 |
| – Japanese | 61 | 43.53 | 52.21 | +8.68 | 52.44 |

- **The range in brackets** has the true gain with 95% confidence. For that, we drew whole groups of
  related questions again and again. The rows for single languages have no such range, so take them as
  a description.
- **Our test** has 300 questions for the catalog of depositar, and we scored it once. For one of them, we
  know no fitting dataset, so 299 count. Two language models wrote the questions and graded the results.
  No person did.
- **The public test** has grades from people. Of its 130 questions, 26 have no fitting dataset and don't
  count. The model only had to sort about 79 datasets for each question, not to search a catalog.
- **English is unclear.** The published model is 2.30 points below the base model on our test, and 9.32
  above it on the public one. On our test, the right dataset was less often in the first ten: for 88.19% of
  the questions, the mean of the three trainings, against 91.67%.

### Which file has which score

| File | Our test | Public test | SHA-256 |
| --- | ---: | ---: | --- |
| `depositarai-dataset-search-embeddinggemma-2-Q8_0.gguf` | 72.50 | 51.35 | `2751717b7c04c22bc7f67c16aaec05388d71aa3b43f08398e8cf5cb9755c9d6f` |
| `model.safetensors`, full precision | not measured | 50.81 | `e38b464a8f02c92a9c8ba396fa45bf4a602561464735856a866033481c0279be` |

We scored the 8-bit weights before the file got its list of languages, its tags and its chat template. All
413 blocks of weights are the same, byte for byte, and so are the numbers for the 104 public questions. A
request with text gives the same tokens as our tests.

**Try it yourself.** The [public test](https://github.com/ThreeMonth03/depositarAI-research/blob/main/embedding/bv5/MODEL_CARD.md#check-it-yourself)
needs only public files, no account and no graphics card.

## What it gets wrong

We read 12 questions of our test for which it found nothing that fits.

- **Nearly identical records,** 5 of the 12. The model found the right kind of report, but from another
  county, batch or phase. The person then gets data about the wrong place or time. So let people filter by
  both as well.
- **A Chinese question for an English record,** 3 of the 12. Chinese records about a similar subject came
  first.
- **Dutch** is in the training, but we haven't tested it. We haven't tested other catalogs either.
- **The gain is for the search by meaning alone.** Whether a whole search gets better, together with a
  search by words and a second sorting, is a
  [separate question](https://github.com/ThreeMonth03/depositarAI/issues/698).
- It can't read pictures or sound. The base model can. The example only needs `pillow` and `torchvision`
  because the library asks for them.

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
