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

# Llama-depositarai-dataset-search-embeddinggemma-2

This embedding model is for one task: **a search through descriptions of datasets, by vectors alone.** It turns a
question and a description into two lists of 768 numbers, the vectors. The closer they are, the better the dataset
fits the question. So a data catalog can find a dataset although its description uses other words than the question.

It is the text part of EmbeddingGemma 2 from Google, trained further with 14,514 pairs of a search query and
a text. "We" are the project [depositar AI](https://github.com/ThreeMonth03/depositarAI): one developer with
AI agents. It searches depositar, a public catalog of research data, which doesn't run or endorse it.

**Why "Llama"?** The licence of Llama 3.2 asks for this name, because a model made from Llama 3.2
[helped to filter our training data](#how-it-was-made). No weights of Llama are in this model.

## Does it fit?

| You have | Our advice | Why |
| --- | --- | --- |
| Questions in Traditional Chinese, and no other search than this one | Compare it with the base model on your own questions | It sorted datasets better, with 69.57 against 63.91 of [100 points](#results). But language models wrote and graded these questions, and no public test has Chinese |
| The same in Japanese | The same | Better, too: 85.81 against 77.94 on 30 questions of ours, and 52.44 against 43.53 on 61 public ones with grades from people. These are few, and we didn't test whether it is chance |
| Mainly questions in English | Start with [the base model](https://huggingface.co/google/embeddinggemma-2) | Our own test got worse, 76.92 against 79.22. A public test got better, 49.81 against 40.49 |
| Mainly short records, up to about 800 characters with all details | Expect no gain | −0.25 points as the mean of three trainings (124 questions, not tested for significance) |
| Also a search by words, or a second model that sorts the results again | Start with the base model | There, it was slightly worse on our site, perhaps by chance. **We don't use it ourselves** ([numbers](#in-a-whole-search)) |
| Another task or another kind of text | Another model | We only tested the search for datasets |

| At a glance | |
| --- | --- |
| Size | 270 million parameters: 1.1 GB in full precision, 0.3 GB with 8 bits |
| Hardware | No graphics card needed. The 8-bit file took 0.5 GB of memory. One core of an older processor took 0.2 s for a question and 2.6 s for a text of 180 tokens ([method](https://github.com/ThreeMonth03/depositarAI-research/blob/main/embedding/bv5/MODEL_CARD.md#serving-footprint-and-latency)) |
| Longest text | 2,048 tokens in our tests. The training read at most 384 of a text and 96 of a question |
| Languages of the training | Chinese, English, Japanese and Dutch. We tested the first three |
| Licence | Apache-2.0, also for commercial use ([details](#what-you-may-do-with-it)) |

## Use it

The example ran with these versions on Python 3.12 and Linux, without a graphics card. It loads
`model.safetensors` in full precision. Our own test only scored the [8-bit file](#with-llamacpp).

```sh
pip install "sentence-transformers==6.3.0" "transformers==5.27.1" "torch==2.15.0" \
  "torchvision==0.29.2" "pillow==13.0.0"
```

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "threemonth03/Llama-depositarai-dataset-search-embeddinggemma-2"
)


def text(record):
    """Write the title of a CKAN record before its description."""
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

The first record has to win:

```text
tensor([[0.6970, 0.4067]])
```

In half precision and in llama.cpp, the numbers differed by up to 0.0011 in our runs.

**`encode_document()` differs from our tests.** It writes `title: none | text: ` before every text. Here that gives
0.7483 and 0.4360, and we haven't measured what it costs in a search. `encode_query()` adds the same words as above.

### With llama.cpp

Download the 8-bit file, start [llama.cpp](https://github.com/ggml-org/llama.cpp), and leave it running:

```sh
pip install huggingface_hub
hf download threemonth03/Llama-depositarai-dataset-search-embeddinggemma-2 \
  Llama-depositarai-dataset-search-embeddinggemma-2-Q8_0.gguf --local-dir search
```

```sh
llama-server -m search/Llama-depositarai-dataset-search-embeddinggemma-2-Q8_0.gguf \
  --port 8081 --embedding --pooling mean -c 2048 -ub 2048
```

**Keep `-ub 2048`,** or the server refuses every text of more than 512 tokens.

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

1. **Write all details of a record into its text.** All our scores belong to texts of this form, here for an
   invented record. We haven't measured title and description alone, as in the example above.

   ```
   title: Bus stops in Taipei | text: bus-stops Bus stops in Taipei Taipei City
   CC BY 4.0 bus transport CSV temporal absent bbox absent stops.csv CSV Names
   and coordinates of all bus stops One row for each stop
   ```

   It is one line: short name, title, publisher, licence, tags, file formats, time and area ("absent" if
   unknown), names and formats of the files, description, and descriptions of the files. In our tests, text from the files can stand before all that.
2. **Cut long texts into parts** of about 800 characters, and write the title before each part. A dataset
   counts with its best part.
3. **Encode the whole catalog again when you change the model,** also from the base model. Use the same file for
   the records and the questions.

## Results

### By vectors alone

Both models have 8 bits. The score is nDCG@10 × 100: how near to the top the fitting datasets stand among the first
ten results. 100 is the best possible order. A dataset fits if the judges gave it 1 or 2 on a scale from 0 to 2. We
trained the model three times. The published training had the middle score on other questions, and we chose it before
the test.

| Questions | Number | Base model | **Published 8-bit file** | Mean of three trainings | Gain of the mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Our test** | 299 | 67.82 | **72.50** | 71.96 | +4.14 [1.84, 6.38] |
| – Traditional Chinese | 199 | 63.91 | **69.57** | 68.20 | +4.29 |
| – English | 48 | **79.22** | 76.92 | 79.47 | +0.25 |
| – Japanese | 30 | 77.94 | **85.81** | 82.61 | +4.67 |
| – Chinese mixed with another language | 22 | 64.47 | **71.18** | 75.02 | +10.55 |
| **Public test**, [NTCIR-16 Data Search 2](https://huggingface.co/datasets/mpkato/ntcir_data_search) | 104 | 42.27 | **51.35** | 50.53 | +8.25 [4.20, 12.20] |
| – English | 43 | 40.49 | **49.81** | 48.14 | +7.65 |
| – Japanese | 61 | 43.53 | **52.44** | 52.21 | +8.68 |

- **The range in brackets** is a 95% interval for the mean of three trainings, not for the published file.
- **Our test** has 300 questions for the catalog of depositar, and we scored it once. For one of them, we
  know no fitting dataset. Two language models, Claude and Codex, wrote the questions and graded the results.
- **The public test** has grades from people. Of its 130 questions, 26 have no fitting dataset. The model only had
  to sort about 79 datasets for each question. 554 pairs of the training come from other questions of the
  same collection.
- **English is unclear.** In our test, the first ten results held the right dataset, the one for which the question
  was written, for 91.67% of the questions with the base model, and for 88.19% as the mean of three trainings.
  For the published file, we don't know it.
- **Mixed with BM25,** a common search by words, at equal weight, the published file fell from 72.50 to 55.32 in
  our test, and the base from 67.82 to 53.97. One reason: for half of the Chinese and mixed questions, the writers
  had to avoid the words of the title, so BM25 finds little there.

### In a whole search

The search of our site also looks for words, and a second model sorts the results again. We put the 8-bit
file into it in place of the base model, and changed nothing else:

| 75 questions of another test | Base model | Published 8-bit file | Difference, rounded last |
| --- | ---: | ---: | ---: |
| nDCG@10 × 100 | 93.12 | 92.65 | −0.46 [−4.18, 2.86] |
| Questions whose known dataset was in the first ten | 75 | 73 | −2 |

The range contains zero, so this can be chance. But it broke three of the
[four rules](https://github.com/ThreeMonth03/depositarAI/issues/698) that we had set before.

### Which file has which score

| File | Bytes | Our test | Public test | SHA-256 |
| --- | ---: | ---: | ---: | --- |
| `Llama-depositarai-dataset-search-embeddinggemma-2-Q8_0.gguf` | 309,855,200 | 72.50 | 51.35 | `2751717b7c04c22bc7f67c16aaec05388d71aa3b43f08398e8cf5cb9755c9d6f` |
| `model.safetensors`, full precision | 1,084,061,440 | not measured | 50.81 | `e38b464a8f02c92a9c8ba396fa45bf4a602561464735856a866033481c0279be` |

**The two tests by vectors alone ran an earlier copy of the 8-bit file** (SHA-256 `d51c79a0…`). Then we added
metadata of the base model's file, such as the languages, and left the weights as they were. In llama.cpp b12532, both
copies gave the same vectors for the 104 public questions, byte for byte. The whole search ran the published file.

**Check it yourself.** The
[public test](https://github.com/ThreeMonth03/depositarAI-research/blob/main/embedding/bv5/MODEL_CARD.md#check-it-yourself)
needs only public files and no account. It should give 50.81 for `model.safetensors` and 42.23 for the base
model.

## What it gets wrong

We read 12 of the 31 questions of our test for which no training had a fitting dataset in the first ten. One of
these 12 isn't an error: every model put the right dataset first, but the judges couldn't decide whether it fits.

- **Nearly identical records,** 5 of the 12: the right kind of report, but from another county, batch or phase. So
  let people filter by place and time as well.
- **A Chinese question for an English record,** 3 of the 12. Similar Chinese records came first.
- **Another name for a place,** 2 of the 12, such as a landmark.
- **One detail among many** in the record, 2 of the 12.

**Not tested:** Dutch, which is in the training, Simplified Chinese, and a search in any other catalog. The model
can't read pictures or sound.

## How it was made

**Data.** The [14,514 pairs](https://github.com/ThreeMonth03/depositarAI-research/releases/tag/b-v5) are public.
No language model wrote a question of them:

| Pairs | Question | Text |
| ---: | --- | --- |
| 9,683 | The title or the tags of a record | The record itself, from the open data portals of Taiwan, Japan, the Netherlands and the United States, and from DataCite |
| 4,831 | Written or translated by people, or the name of an article | A record of NTCIR-16, or a part of Wikipedia (DRCD, Mr. TyDi, MKQA, Natural Questions) |

**A pair** is a question and its right text. For example, "evacuation port route san pedro signs" are tags of the
record "Port of Los Angeles Tsunami Evacuation Routes & Signs". So this record is right. Nobody read each pair. For
NTCIR-16, people graded the records.

**How it learned.** The training took 64 pairs at a time. For each question, it had to find the right text among the
texts of these 64, so the other texts were its wrong examples. The data set also has up to four chosen wrong texts
for a question. **This model didn't use them.** In a sample of 200 of them, AI agents found 6 that weren't wrong.

**Filter.** A text that may also answer a question must not count as wrong. NVIDIA's reranker
[Llama Nemotron Rerank 1B v2](https://huggingface.co/nvidia/llama-nemotron-rerank-1b-v2/tree/828765652b05bd439c9789d2a6d093db1caa1443)
(revision `8287656`, [its licences](#what-you-may-do-with-it)), made from Llama 3.2 1B, helped to find them
([details](https://github.com/ThreeMonth03/depositarAI-research/blob/main/embedding/bv5/DATA_CARD.md#models-that-took-part)).

**Training.** Three passes over all pairs, 2.55 hours on one GTX 1080 Ti with 11 GB. We kept the model after the
second pass, which had the best score on other questions. Everybody can
[repeat it](https://github.com/ThreeMonth03/depositarAI-research#repeat-a-training-and-the-public-check) without
the third pass in about 70 minutes. Two repeats on such a card gave the same file.

**Not public:** the questions and grades of our own tests, because published ones can end up in the training of
other models. We left out every pair that shares too many characters with them. This can miss a question that
asks the same in other words.

More details: [model card](https://github.com/ThreeMonth03/depositarAI-research/blob/main/embedding/bv5/MODEL_CARD.md),
[data card](https://github.com/ThreeMonth03/depositarAI-research/blob/main/embedding/bv5/DATA_CARD.md)
and [report](https://github.com/ThreeMonth03/depositarAI-research/blob/main/reports/embedding-second-round.md).

## What you may do with it

| Part | Licence |
| --- | --- |
| These weights and the code on this page | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) |
| The base model, EmbeddingGemma 2 | Apache-2.0 |
| The reranker of the filter, Llama Nemotron Rerank 1B v2. It isn't in this model | [OpenMDW-1.1](https://openmdw.ai/license/1-1/) and the [Llama 3.2 Community License](https://www.llama.com/llama3_2/license/) |
| The training data | Each source has its own: public domain, open government licences, CC BY, CC BY-SA and Apache-2.0. The file `NOTICE` names them |

You may use, change and sell the model. If you pass it on, keep the files `LICENSE` and `NOTICE`, and say what
you changed. If you train it further, the careful answer is to begin the new name with "Llama" as well.

DRCD, MKQA, Natural Questions and the texts of Wikipedia have a share-alike licence. Lawyers don't agree whether
that also binds the weights, and the careful answer is to treat them like CC BY-SA 4.0
([our reasons](https://github.com/ThreeMonth03/depositarAI-research/blob/main/docs/WEIGHTS.md#share-alike-data)
for Apache-2.0). In our repositories, the programs are under the
[AGPL, version 3 or later](https://www.gnu.org/licenses/agpl-3.0.html), and our texts under CC BY-SA 4.0.

## Version

This is version 1 of December 31, 2026. The names of its files, the SHA-256 [above](#which-file-has-which-score) and
the tag `v1` stay. We plan no version 2. If there is one, it gets a tag of its own and numbers from the same tests,
and stands beside this one.

## Report a fault

Open an [Issue](https://github.com/ThreeMonth03/depositarAI-research/issues) with the file, the program and its
version, the text and what you expected. Issues are public. If it is about private data, leave out the details
and ask for a private contact.

## Cite

```bibtex
@misc{llama-depositarai-dataset-search,
  author = {Chang, Chun-Shih},
  title  = {Llama-depositarai-dataset-search-embeddinggemma-2},
  year   = {2026},
  url    = {https://huggingface.co/threemonth03/Llama-depositarai-dataset-search-embeddinggemma-2}
}
```

Please cite [EmbeddingGemma 2](https://arxiv.org/abs/2610.37364) as well.
