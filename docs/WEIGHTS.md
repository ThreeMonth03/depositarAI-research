# Publish the weights

Three of our models are on Hugging Face, where others can use them. This page says which licence the first two
have and why, and how we published them. The third one is the
[question reader](https://huggingface.co/threemonth03/depositarai-question-reader-nemotron-3.5-bolt-e4b),
public since January 1, 2027. [Its model card](../reader/MODEL_CARD.md#base-model-and-licence) explains its licences.

| Model here | Name on Hugging Face | Another good name | Licence |
| --- | --- | --- | --- |
| [Scope classifier r16](../scopeft/MODEL_CARD.md) | [`depositarai-request-filter-ministral-3-8b`](https://huggingface.co/threemonth03/depositarai-request-filter-ministral-3-8b) | `depositarai-scope-ministral-3-8b` | Apache-2.0 |
| [Embedding model r07](../embedding/bv5/MODEL_CARD.md) | [`Llama-depositarai-dataset-search-embeddinggemma-2`](https://huggingface.co/threemonth03/Llama-depositarai-dataset-search-embeddinggemma-2) | `Llama-depositarai-dataset-embedding-270m` | Apache-2.0 |

A name says who made the model, what it does and which model it comes from. "Scope" only makes sense to
somebody who knows our code. r07 begins with "Llama" because [a licence asks for it](#why-one-name-begins-with-llama).
The account on Hugging Face is `threemonth03`, in small letters. An address with
capital letters only leads there by a detour.

## What is published, and what isn't

A model gets a page of its own if a test shows its gain, and if the page says where it doesn't help:

- **The request filter** is in use in the product. It refuses fewer questions about data than its base, and
  lets a little more of the others through.
- **The embedding model** finds datasets better by vectors alone. The product doesn't use it, because
  [the whole search was slightly worse](../embedding/bv5/MODEL_CARD.md#in-the-whole-search-of-the-product),
  perhaps by chance.
- **The question reader** passed the product's own test. There it was much faster than gpt-oss 20B, on one card.
- **The other models of this repository** aren't published. r07 is better than those of the first round, and the
  other studies were stopped.
- **Our test questions and their grades** stay private, because published questions can end up in training
  data.
- **The training data of both** are public: [`b-v5`](https://github.com/ThreeMonth03/depositarAI-research/releases/tag/b-v5)
  for r07, and [`request-filter-data-v1`](https://github.com/ThreeMonth03/depositarAI-research/releases/tag/request-filter-data-v1)
  for the filter. This one lacks 19 of the 709 messages, because they may point to a private person.

## No source is in the way

We read the licences and the pages of the sources on 2026-12-29. None of them forbids training, a use
for money or the publication of weights. We aren't lawyers, and no lawyer has read this page.

| Licence | Sources | What it asks from us | In the way? |
| --- | --- | --- | --- |
| Apache-2.0 | Both base models, Mr. TyDi. r16: GPT-OSS 20B voted on 89 of 1,098 labels | A copy of the licence, a note that we changed the files, and all notices that are there. Neither base model comes with a `NOTICE` file. | No |
| CC BY [4.0](https://creativecommons.org/licenses/by/4.0/legalcode.en), [3.0](https://creativecommons.org/licenses/by/3.0/legalcode.en) | NTCIR, CLINC150, Aegis 2.0, some records of depositar | The names of the authors, the licence and a note about changes. Creative Commons says for models: "attribution could be a simple link to the source of the dataset used to train the model." ([guide][cc]) | No |
| CC BY-SA [4.0](https://creativecommons.org/licenses/by-sa/4.0/legalcode.en), [3.0](https://creativecommons.org/licenses/by-sa/3.0/legalcode.en) | r07: DRCD, MKQA, Natural Questions, the texts of Wikipedia. r16: Dolly, some records of depositar | The same, and that adapted material gets the same licence. [See below](#share-alike-data). | No |
| [Open Government Data License 1.0](https://data.gov.tw/license) of Taiwan | r07: the Taiwanese portal. r16: some records of depositar | "he/she must make an explicit notice of statement as attribution". Without it, the rights are "deemed to have been void ab initio", so this is the strictest one. It is enough to follow CC BY 4.0 (section 4.2). | No, with the notice |
| [Public Data License 1.0](https://www.digital.go.jp/resources/open_data/public_data_license_v1.0) of Japan | r07: e-Gov | "本コンテンツを利用する際は出典を記載してください": name the source, and say that we edited the texts. | No |
| [Terms of e-Stat](https://www.e-stat.go.jp/terms-of-use) | r07: some records of NTCIR | The same. It is also enough to follow CC BY 4.0. | No |
| MIT | r16: HH-RLHF, Gandalf | The copyright line and the licence with "substantial portions" of the data. They stand in the release of the messages, and the notice beside the weights names both sources. Anthropic adds that its data "are intended for research purposes". This is a wish, not a condition of the licence. | No |
| CC0 or public domain | DataCite, data.overheid.nl, Data.gov, some records of depositar | Nothing | No |
| [Gemma Terms of Use](https://ai.google.dev/gemma/terms) | r16: Gemma 3 4B voted on 89 of 1,098 labels | The terms bind models that are trained to "perform similarly to Gemma". Ours learned three decisions, and Google "claims no rights in Outputs". | No |
| [Llama 3.2 Community License](https://www.llama.com/llama3_2/license/), beside [OpenMDW-1.1](https://openmdw.ai/license/1-1/) | r07: [a reranker of NVIDIA](https://huggingface.co/nvidia/llama-nemotron-rerank-1b-v2/tree/828765652b05bd439c9789d2a6d093db1caa1443), made from Llama 3.2 1B, filtered the wrong documents | A name that begins with "Llama". [See below](#why-one-name-begins-with-llama). OpenMDW-1.1 asks nothing for the results of a model. | No, with the name |
| Terms of [Anthropic](https://www.anthropic.com/legal/consumer-terms) and [OpenAI](https://openai.com/policies/row-terms-of-use/) | r07: Claude and Codex judged samples of the data and wrote and graded our own questions. r16: an AI agent decided 14 labels | Not to train models that compete with theirs. Ours sort datasets and requests. | No |

### Why one name begins with "Llama"

Section 1.b.i of the Llama 3.2 Community License says: "If you use the Llama Materials or any outputs or results of
the Llama Materials to create, train, fine tune, or otherwise improve an AI model, which is distributed or made
available, you shall also include “Llama” at the beginning of any such AI model name."

- **This may reach r07.** The scores of NVIDIA's reranker decided which documents may be right answers, and the
  training doesn't count those as wrong. The effect is small: in each pass, at most 45 of 913,682 comparisons
  with a wrong document were left out, for this or another reason. The wrong documents that it let through weren't used. It also isn't
  sure that a model that NVIDIA made from Llama belongs to the "Llama Materials". But the sentence doesn't clearly
  exclude our case, so we took the careful reading.
- **"Built with Llama" and a copy of the licence aren't needed.** They are for those who publish the Llama
  Materials or something "that contains any of them". r07 contains no weights of Llama.
- **Our model may only use the word for this purpose.** That is what section 5.a allows.
- **The request filter keeps its name.** No model that comes from Llama had a part in it.

### Share-alike data

**Lawyers don't agree** whether weights are adapted material of the texts that a model has read.

- **Many say no.** The licence binds what is "derived from or based upon" the text in a way for which
  copyright asks permission. Creative Commons writes that in many cases, "neither the AI model nor its
  outputs would be considered to be derivative works of training data" ([analysis][ccpdf]).
- **The careful answer is yes.** The same organization advises that whoever wants to be on the safe side
  should "use the same CC license as the original works" ([guide][cc]). It adds that its guide "is likely
  to lead to overcompliance with both copyright law and CC license terms".
- **Courts ask whether the weights contain the text.** In Munich, a language model that gave back song
  texts almost word for word did contain copies of them
  ([42 O 14139/24](https://www.justiz.bayern.de/gerichte-und-behoerden/landgericht/muenchen-1/presse/2025/11.php),
  November 2025, perhaps not final). In England, weights without a copy of the work aren't an infringing
  copy ([[2026] EWCA Civ 1599](https://caselaw.nationalarchives.gov.uk/ewca/civ/2026/1599), December
  2026). Neither case was about a share-alike licence.

**Our two models had no reason to learn the texts by heart.** r07 can't write: it only gives numbers. The
training of r16 only rewarded the right decision, never the words of a message. We haven't tested whether
r16 can repeat one.

**What others do.** They publish such weights under free licences without share-alike:

| Model | Licence of the weights | Share-alike data that its page names |
| --- | --- | --- |
| [Granite Embedding 278M](https://huggingface.co/ibm-granite/granite-embedding-278m-multilingual) from IBM | Apache-2.0 | English Wikipedia, Natural Questions |
| [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | Apache-2.0 | Simple Wikipedia, Natural Questions |
| [Dolly](https://github.com/databrickslabs/dolly) from Databricks | "licensed for commercial use" | databricks-dolly-15k, the same set as ours |

**So we recommend Apache-2.0 for both,** the licence of both base models. The texts of r07 stay public
under their own licences. If you want the careful answer instead, publish under CC BY-SA 4.0. Material
under BY-SA 3.0 may move to it, and Apache-2.0 allows it for our changes. Then a company that avoids
share-alike can't use the model.

This licence is for the weights and for the files beside them. The code of this repository is under
AGPL-3.0-or-later.

[cc]: https://creativecommons.org/using-cc-licensed-works-for-ai-training-2/
[ccpdf]: https://creativecommons.org/wp-content/uploads/2025/05/Using-CC-licensed-Works-for-AI-Training.pdf

## What stands beside the weights

| File | Request filter | Embedding model |
| --- | --- | --- |
| Weights | `depositarai-request-filter-ministral-3-8b-Q4_K_M.gguf`, 5,198,393,184 bytes, SHA-256 `d98cbb86…` | `model.safetensors`, 1,084,061,440 bytes, SHA-256 `e38b464a…`, and `Llama-depositarai-dataset-search-embeddinggemma-2-Q8_0.gguf`, 309,855,200 bytes, SHA-256 `2751717b…` |
| From this repository | All files of [`scopeft/page`](../scopeft/page): the page, the notice, both prompts, and `params` for Ollama | All files of [`embedding/bv5/page`](../embedding/bv5/page) but `public-check.toml`: the page, the notice, and the two settings files that leave out pictures and sound |
| `LICENSE` | The [text of Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0.txt) | The same |
| For Ollama | `Modelfile`: the product's, with the name of this file and the two values of `params`. `template`: the text between the quotes after `TEMPLATE` in the product's [Modelfile](https://github.com/ThreeMonth03/depositarAI/blob/main/deploy/models/ollama/ministral-3/Modelfile) | – |
| Attribution | `depositar-records.txt`, also in `scopeft/page`: title, publisher, licence and address of the 83 records of depositar behind 139 of the 709 rows | – (it is in the [release `b-v5`](https://github.com/ThreeMonth03/depositarAI-research/releases/tag/b-v5)) |
| From the base model | – | At the revision of the card: `tokenizer.json` with 32,170,510 bytes, `tokenizer_config.json`, `modules.json`, `config_sentence_transformers.json`, `preprocessor_config.json`, `processor_config.json`, `1_Pooling`, `2_Normalize` |

## The order

1. Merge the cards and this page after the product has its licence
   ([#1562](https://github.com/ThreeMonth03/depositarAI/issues/1562)). Both published pages link to them.
2. Give the page of r07 its new name while it is still private:

   ```sh
   hf repos move threemonth03/depositarai-dataset-search-embeddinggemma-2 \
     threemonth03/Llama-depositarai-dataset-search-embeddinggemma-2
   hf models info threemonth03/Llama-depositarai-dataset-search-embeddinggemma-2 \
     --expand private,siblings
   ```

   The second command must show `private` as true, and all files. The page of the filter got its name in the
   same way, stayed private and kept its files. Hugging Face
   [leads the old address to the new one](https://huggingface.co/docs/hub/repositories-settings#renaming-or-transferring-a-repo).
3. Upload the files, and delete the 8-bit file with the old name:

   ```sh
   hf repos delete-files threemonth03/Llama-depositarai-dataset-search-embeddinggemma-2 \
     depositarai-dataset-search-embeddinggemma-2-Q8_0.gguf
   ```

   Then try them once more from your own disk: `LOCAL_PAGES` has one folder for each
   page, with the name of the page and all its files.

   ```sh
   python scripts/check_pages.py NEW_FOLDER LOCAL_PAGES
   ```

4. Make the release `request-filter-data-v1` of this repository, because the page of the filter links to it. Its
   files are `training-messages.jsonl`, `README.md` and `SHA256SUMS`.
5. Set the tag `v1` on both pages, because each page names it. Make both pages public, and start the same
   program without `LOCAL_PAGES`. It uses no account. It needs `llama-server`, and Ollama has to run.

   ```sh
   hf repos tag create threemonth03/depositarai-request-filter-ministral-3-8b v1
   hf repos tag create threemonth03/Llama-depositarai-dataset-search-embeddinggemma-2 v1
   ```

6. If a result is wrong, correct the page, set the tag again and start again. The weights of a version never
   change. Other weights get a tag of their own.
7. On the same day, merge the change that says that the weights are public. Until then, both cards say "The
   weights aren't public yet", and the README and the report of the second round say the same.
8. Put the address with the commit into `SCOPE_WEIGHTS_URL` of the product, and merge that change.

Only step 5 can try two things: `hf download` and the links to this repository. Every other command of both
pages has run from the disk before.
