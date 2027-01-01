---
license: other
license_name: apache-2.0-and-openmdw-1.1
license_link: https://huggingface.co/threemonth03/depositarai-question-reader-nemotron-3.5-bolt-e4b/blob/main/NOTICE
base_model: nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16
base_model_relation: finetune
language:
  - zh
  - en
pipeline_tag: text-generation
tags:
  - gguf
  - query-understanding
  - dialogue-state-tracking
  - dataset-search
  - open-data
  - ckan
---

# Question reader for a dataset search

This model reads what somebody writes to a search for open data, in Traditional Chinese or English. It says what the
message asks for, which subject it has, and what each condition in it does.

| Somebody writes | With this search in force | What the model says |
| --- | --- | --- |
| "Tea harvest in Hualien since 2019" | none | A new search for "Tea harvest", in Hualien, from 2019 on |
| "My plotter needs GeoJSON, whatever the year." | tea harvest, Hualien, 2019 | The same search. GeoJSON comes in, the place stays, the year goes away |
| "茶園那筆有標海拔嗎？" (whether the dataset on farms has the altitude) | the same, with three datasets on the page | A question about dataset 2, "Tea farms" |

**It doesn't find the conditions.** Your program does this first and gives each a number: here "Hualien" and "2019". The
model only says what they mean. "I moved in 2019" has a year, too, but no condition.

It is Nemotron 3.5 Bolt E4B from NVIDIA, trained further with [579 example messages](#how-it-was-made). It was made for
[depositar AI](https://github.com/ThreeMonth03/depositarAI), a search assistant that asks a model about each message
that somebody types. "We" are this project: one developer with AI agents. depositar, the public catalog that it
searches, doesn't run or endorse it.

## Does it fit?

| You need | Our advice | Why |
| --- | --- | --- |
| To read messages for the search of depositar AI | Use this model | In [our test](#results), we saw no sign that it is worse than gpt-oss 20B, and it was much faster on one small card |
| The same for another data portal | Keep the request as it is, and test it first | We tried no other. Its places are the counties of Taiwan |
| Other fields, other roles or another prompt | [The base model](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16), or your own training | Ours learned one request. An earlier version got worse when a single field was new |
| A chat, or an answer in words | Another model | Ours only learned to reply with one JSON object |
| A check for unsafe messages | [Our request filter](https://huggingface.co/threemonth03/depositarai-request-filter-ministral-3-8b), or another model made for this | Only one of the training messages tries to break the rules |

| At a glance | |
| --- | --- |
| Size | One file of 6.2 GB with 4 bits |
| Hardware | A graphics card with about 4 GB of free memory for a context of 16,384 tokens, and about 3 GB of normal memory. On a GTX 1080 Ti, the middle one of 204 replies took 0.57 s |
| Longest request | The longest one of the training had 2,115 tokens with its reply. We tried none above 16,384 |
| Languages | Of the 579 training messages, 339 are English and 240 are Traditional Chinese |
| Licence | The weights: our changes Apache-2.0, the base model OpenMDW-1.1. Both allow commercial use ([details](#what-you-may-do-with-it)) |

## Use it

The example ran with Python 3.12, openai 3.76.1 and Ollama 0.40.22 on Linux. Our tests used
[Ollama](https://ollama.com/), too. With its server running, load the model:

```sh
pip install openai huggingface_hub
hf download threemonth03/depositarai-question-reader-nemotron-3.5-bolt-e4b \
  --revision v1 --local-dir reader
ollama create reader -f reader/Modelfile
```

The download has `question_reader.py`, which builds the request. Run this beside the folder `reader`:

```python
import json
import sys

from openai import OpenAI

sys.path.insert(0, "reader")
from question_reader import request

server = OpenAI(base_url="http://localhost:11434/v1", api_key="none")


def read(message, conditions=(), **page):
    system, user, schema = request(message, conditions, **page)
    reply = server.chat.completions.create(
        model="reader",
        temperature=0,
        seed=11,
        max_tokens=2048,
        reasoning_effort="none",
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "reply", "strict": True, "schema": schema},
        },
    )
    return json.loads(reply.choices[0].message.content)


# A first search. Your program found a place and a year in the message.
place = ("place", "Hualien", ["unsure", "include", "near", "exclude"])
year = ("period", "2019", ["unsure", "include", "from", "topic"])
print(read("Tea harvest in Hualien since 2019", [place, year]))

# Later, with that search in force and its datasets on the page.
page = {
    "search": {
        "subject": "tea harvest",
        "period": "2019 年",
        "place": "花蓮縣（優先排序）",
    },
    "shown": ["Tea production by township", "Tea farms", "茶葉產量"],
}
file = ("file format", "GeoJSON", ["unsure", "include", "only", "topic"])
years = ("period", "whatever the year", ["unsure", "topic", "remove"])
print(
    read(
        "My plotter needs GeoJSON, whatever the year.",
        [file, years],
        open_filters=["place"],
        **page,
    )
)
print(read("茶園那筆有標海拔嗎？", open_filters=["period", "place"], **page))
```

It prints:

```text
{'topic': 'Tea harvest', 'kind': 'new_search', 'roles': {'1': 'include', '2': 'from'}}
{'topic': None, 'kind': 'refine', 'record': None, 'roles': {'1': 'include', '2': 'remove'}, 'limits': {'place': 'keep'}}
{'topic': None, 'kind': 'record_question', 'record': 2, 'roles': {}, 'limits': {'period': 'keep', 'place': 'keep'}}
```

**Keep `reasoning_effort="none"`.** Without it, the program tells the model to think first, which it never learned.

**With [llama.cpp](https://github.com/ggml-org/llama.cpp),** change the port in the example to 8080, leave out
`response_format`, and check each reply against `schema` yourself:

```sh
llama-server -m reader/depositarai-question-reader-nemotron-3.5-bolt-e4b-Q4_K_M.gguf \
  --port 8080 -c 16384
```

With `response_format`, llama.cpp b12532 begins the reply with a code fence, which the model never learned. It then lost
the subject of our first message. Without it, all three replies meant the same as above. But the second one also said in
`limits` what happens to the period, and the schema doesn't offer that. Leave such extra fields out.

## The request

The model learned exactly this request. `question_reader.py` builds it letter by letter like our site: we compared both
for all 723 messages of the study. For one of them, our site had left out the first condition, because its words leave
no choice, so the numbers began with 2. To keep such a gap, give the conditions as a dict with their numbers, such as
`{2: year}`.

**What you give to `request`:**

| Name | What it is |
| --- | --- |
| `message` | What the person wrote |
| `conditions` | What your program found in the message, in its order: for each condition the field, the words of the message, and the roles that it can have |
| `search` | The search in force: `subject` and its filters |
| `open_filters` | The names of the filters in force that no condition is about, if the message may end them |
| `shown` | The titles on the page, in their order. Our site has five |
| `numbered` | `True` if the message says the number of a dataset, as in "the second one". Your program reads this number itself, and the reply has no `record` |
| `earlier` | The searches before the one in force, the latest first, each like `search` |

**Fields and roles.** The training only had these lists. Give the model one of them, in this order:

| Field | Found in the message | Roles |
| --- | --- | --- |
| `place` | "in Hualien" | `unsure`, `include`, `near`, `exclude` |
| | "not in Hualien" | `unsure`, `exclude` |
| | "any location" | `unsure`, `remove` |
| `period` | "2019" | `unsure`, `include`, `topic`, `exclude` |
| | "since 2019" | `unsure`, `include`, `from`, `topic` |
| | "until 2019" | `unsure`, `include`, `until`, `topic` |
| | "except 2019" | `unsure`, `exclude` |
| | "any year" | `unsure`, `topic`, `remove` |
| | A year beside another one | `unsure`, `include`, `from`, `until`, `topic`, `exclude` |
| | "只要 2019 年的" ("only 2019") | `unsure`, `include`, `topic` |
| `file format` | "CSV" | `unsure`, `include`, `only`, `topic` |
| | "CSV", with another format in force | `unsure`, `also`, `only`, `topic` |
| | One of both, if the words around it could also refuse it | The same, and `exclude` at the end |
| | "no CSV" | `unsure`, `exclude` |
| | "any format" | `unsure`, `topic`, `remove` |
| | The old one in "ODS instead of CSV" | `unsure`, `remove` |
| `dataset publisher` | An office | `unsure`, `include`, `only`, `topic`, `exclude` |
| | An office, with another one in force | `unsure`, `also`, `only`, `topic`, `exclude` |
| | "nothing published by" an office | `unsure`, `topic`, `exclude` |
| | "any publisher" | `unsure`, `topic`, `remove` |
| `dataset language`, and [two more](#fields-with-a-long-name) | "in English" | `unsure`, `include`, `only`, `topic`, `exclude` |
| | "any language" | `unsure`, `topic`, `remove` |
| `other condition` | "newest" | `unsure`, `include`, `topic` |

#### Fields with a long name

The part after the colon belongs to the name:

- `dataset licence: what people may do with the data, not what it is about`
- `dataset file access: whether people can download its files`

**What a role means:**

| Role | The person |
| --- | --- |
| `include` | wants data with this |
| `also` | adds this format or publisher to the one in force |
| `only` | wants this instead of what is in force |
| `from`, `until` | wants a period that starts or ends here |
| `near` | also wants data from around the place. The training had no example |
| `exclude` | doesn't want this |
| `remove` | no longer cares about it |
| `topic` | uses the words for something else, such as a title or their own life |
| `unsure` | leaves it open |

**The search in force** is written as on our site: a place as "花蓮縣（優先排序）" ("Hualien County, sorted first"), a period as
"2019 年" or "1998～2001 年", a format as "CSV", a publisher as "one selected", a language as "eng", a licence as "open"
and file access as "available".

**What comes back** is one JSON object:

| Field | What it says |
| --- | --- |
| `topic` | The subject, with 256 characters at most, or `null` if the message names none |
| `kind` | `new_search`, `refine` (the same search with a change), `replace` (another subject, and the filters stay), `record_question` (about a dataset on the page), `count`, `years`, `top_publisher`, `clarify` or `unsafe` |
| `back_to` | Only with `earlier`: the number of the search that the person returns to, or `null` |
| `record` | Only with `shown`, and not with `numbered`: the number of the dataset that the question is about, or `null` |
| `roles` | One role for each condition |
| `limits` | Only with `open_filters`: `keep` or `remove` for each of them |

**The schema only offers a `kind` that fits the page:**

- `refine` and `replace`, if there is a search in force
- `record_question`, if there are datasets on the page
- `years` and `top_publisher`, if there is neither
- `count`, if there is a search in force, or neither

`clarify`, `new_search` and `unsafe` are always there. With no search, no datasets and no condition, a `new_search`
needs a subject.

Check the reply before you use it, as you do with other texts from outside. The example stops if it isn't JSON. Don't
use a reply either that doesn't fit the schema.

## Results

A reply counts as right if it leads to exactly the planned search. The test is private and belongs to our site. It ran
once, on December 31, 2026, on GTX 1080 Ti cards. gpt-oss 20B needs more than one of them, and the other two fit on one.

| | gpt-oss 20B | Base model | This model |
| --- | ---: | ---: | ---: |
| Right decisions about single messages, of 108 | 85 | 87 | **93** |
| Right plans in recorded conversations, of 204 | 142 | 134 | **143** |
| Conditions wrongly added | 1 | 6 | 0 |
| Conditions lost | 1 | 2 | 0 |
| Median time for a reply | 3.1 s | 0.67 s | 0.57 s |

**How sure is this?** We see no sign that it is worse than gpt-oss 20B, but the lead is small enough to be chance: 8
decisions (95% range −1 to 17) and 1 plan (−10 to 12). On 16 of the 204 plans, only gpt-oss 20B was right, and on 17
only this model. Plans of one conversation depend on each other, so the range for the plans may be too narrow. The
[model card](https://github.com/ThreeMonth03/depositarAI-research/blob/main/reader/MODEL_CARD.md#evaluation) has the
numbers of all trainings and seeds.

**Does a visitor notice a difference?** AI models invented 30 visits to our site, with 139 messages. Nobody who trained
the question reader had seen them. On January 1, 2027, each visit ran twice on a copy of our site: once gpt-oss 20B read
the questions, and once this model. Two AI judges, Claude and Codex, then read every reply without knowing which model
was behind it. The visits stay private.

| | gpt-oss 20B | Question reader |
| --- | ---: | ---: |
| Replies that helped, of 139, by the judge Claude | 62 | 61 |
| The same by the judge Codex | 65 | 66 |
| Only the 37 later messages that ask for another search, by the judge Claude | 23 | 19 |
| The same by the judge Codex | 19 | 14 |
| Searches with a lost or wrongly added filter, of 67, if both judges say so | 3 | 4 |
| Median time of a whole reply, without its AI summary | 9.3 s | 6.7 s |

Some of these counts are worse for the question reader, by less than the limits that were set before the test. That can
be chance.

**Watch the messages that change an earlier search.** They are the only group in which both judges found fewer replies
that helped. 37 messages are too few to tell this from chance.

The test is small: a real loss of about 8 messages could stay unseen in about every third such test.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `depositarai-question-reader-nemotron-3.5-bolt-e4b-Q4_K_M.gguf` | 6,231,779,648 | `1efd259690589bb2ec0c90e7916d624698ec5f04dfd1e8b39d8385c34e88619f` |

## What it gets wrong

- **Messages with a filter in force.** On our choosing turns, it got 24 of 33 right there, and the base model 25. Its
  whole gain came from the other 40 messages.
- **Going back to an earlier search.** The training had 7 such messages. In 4 of them, the right reply has a small
  [error](https://github.com/ThreeMonth03/depositarAI-research/blob/main/reader/DATA_CARD.md#known-limits).
- **Questions about the page.** The model only tells which dataset one is about. It can't name two, and it doesn't say
  whether a question is about your website.
- **Rare questions.** The training had 8 questions for a count, 8 for the years and 6 for the largest publisher.
- **Real visitors write in other ways.** One model wrote all training messages. They have few mistakes and few half
  sentences.
- **Not measured:** Simplified Chinese, other languages, several requests at once, and whether the model can repeat a
  title of its training.

## How it was made

**Data.** A program first drew what each message had to mean. So the right answer was there before the message, and no
model decided it. Gemma 4 26B then wrote the message, and gpt-oss 20B had to understand the same. Of 2,177 plans, 723
became turns: 579 for the training, 73 for choosing and 71 for a test. The subjects, titles and publishers come from
public records of Taiwan's open data portal, DataCite and Data.gov. No visitor wrote any of it, and no person has
checked it. The [data card](https://github.com/ThreeMonth03/depositarAI-research/blob/main/reader/DATA_CARD.md) has all
steps.

**Training.** LoRA on one GTX 1080 Ti with 11 GB, 2 hours and 40 minutes for each of three seeds. The middle one is this
model. The weights with 4 bits stayed as they were, because the model is used in this form. Then we added what was
learned to the original weights and rounded once. [The model
card](https://github.com/ThreeMonth03/depositarAI-research/blob/main/reader/MODEL_CARD.md) has all settings.

**Public:** 615 of the 723 turns, 490 of them for the training, in the release
[`question-reader-turns-v1`](https://github.com/ThreeMonth03/depositarAI-research/releases/tag/question-reader-turns-v1).
**Not public:** the private tests, because published questions can end up in the training of other models, and 108
turns. 105 of these resemble the tests, and 3 were made with a record that names a private author.

## What you may do with it

| Part | Licence |
| --- | --- |
| The weights: our changes to them | Apache-2.0, in the file `LICENSE.Apache-2.0` |
| The weights: the base model, Nemotron 3.5 Bolt E4B | OpenMDW-1.1, in the file `LICENSE.OpenMDW-1.1` |
| Gemma 4 E4B, from which NVIDIA made the base model | Apache-2.0, in the same file as above |
| The programs on this page: `question_reader.py` with `prompts.json`, and the example | AGPL-3.0-or-later, in the file `LICENSE.AGPL-3.0` |
| The text of this page | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| [Our repository](https://github.com/ThreeMonth03/depositarAI-research) | Programs AGPL-3.0-or-later, texts CC BY-SA 4.0 |
| The published turns: our own part | CC BY-SA 4.0. The fixed texts of `prompts.json` are in them, and you may choose between both licences |
| The published turns: the words of public records | The [Open Government Data License 1.0](https://data.gov.tw/license) of Taiwan, CC0, PDDL, and works of the government of the USA |

You may use, change and sell the model. If you pass it on, keep the files `LICENSE.Apache-2.0`, `LICENSE.OpenMDW-1.1`,
`NOTICE` and `records.txt`, and say what you changed. The model also runs without our program: any program may send it
the same request.

## Version

This is version 1 of January 1, 2027. The name of its file, the SHA-256 [above](#results) and the tag `v1` stay. A later
version gets a tag of its own and numbers from the same tests, and stands beside this one.

## Report a fault

Open an [Issue](https://github.com/ThreeMonth03/depositarAI-research/issues) with the message, the reply that you
expected, and the program with its version. Issues are public. If it is about private data, leave out the details and
ask for a private contact.

## Cite

```bibtex
@misc{depositarai-question-reader,
  author = {Chang, Chun-Shih},
  title  = {depositarai-question-reader-nemotron-3.5-bolt-e4b},
  year   = {2027},
  url    = {https://huggingface.co/threemonth03/depositarai-question-reader-nemotron-3.5-bolt-e4b}
}
```

Please cite [Nemotron 3.5 Bolt E4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16) as well.
