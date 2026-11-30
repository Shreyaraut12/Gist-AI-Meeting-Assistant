# Gist evaluation tools

This directory contains opt-in evaluation scripts. They are not imported by `app.py`, and the evaluation-only packages are kept out of the production `requirements.txt` so Streamlit Community Cloud does not load extra metric libraries.

## Setup

The runners reuse Gist's existing Python modules and keys, so install the normal project dependencies in a local environment first. Then install only the additional metric packages:

```powershell
python -m pip install -r requirements.txt
python -m pip install -r evaluation/requirements.txt
```

Set the same `GROQ_API_KEY` and, where relevant, `SARVAM_API_KEY` used by the app. The existing `.env` lookup is used. Run commands from the repository root. Only evaluate audio/video and transcripts you are authorized to access and process.

The JSONL files in `evaluation/datasets/` ending in `_template.jsonl` are intentionally unverified placeholders. Replace them with your data and manually checked reference labels, then set `reference_verified` to `true`. The runners reject unverified references. `rag_cases.jsonl` is a small synthetic set authored directly from its included transcript and manually checked; it is useful for trying the four question types, not a benchmark of your project.

## Run each evaluation independently

### Whisper or Sarvam: WER, CER, transcription latency

Audio paths in the dataset are relative to that dataset file. For Whisper:

```powershell
python -m evaluation.transcription --dataset evaluation/datasets/transcription_template.jsonl --provider whisper
```

For Sarvam, provide a manually verified English reference because the existing Sarvam route translates speech to English:

```powershell
python -m evaluation.transcription --dataset evaluation/datasets/transcription_template.jsonl --provider sarvam
```

Audio is normalized/chunked before the transcription timer starts. WER and CER use `jiwer`; lower is better.

### Summarization: ROUGE-1, ROUGE-L, faithfulness

```powershell
python -m evaluation.summarization --dataset evaluation/datasets/summarization_template.jsonl
```

ROUGE-1 and ROUGE-L F1 compare the generated summary with a manually verified reference summary. Factual faithfulness is deliberately left pending: inspect each generated summary and fill `supported_claims` and `total_claims` in the emitted `summarization_<run>_manual_review.csv`. Do not use a model-generated summary as its own reference.

### Action items and decisions: Precision, Recall, F1

```powershell
python -m evaluation.extraction --dataset evaluation/datasets/extraction_template.jsonl
```

Supply manually labeled action items and decisions in the JSON arrays. Matching is strict, normalized exact-item matching; semantically equivalent wording may count as a mismatch, so review examples before interpreting the scores.

### RAG: correctness, context, faithfulness, relevance, abstention, config sweep

Try the four sample types with one configuration first (this makes four chatbot calls):

```powershell
python -m evaluation.rag --dataset evaluation/datasets/rag_cases.jsonl --chunk-sizes 1000 --chunk-overlaps 180 --top-ks 8
```

The sample cases cover simple, compound, paraphrased, and unanswerable questions. For a configuration sweep, pass comma-separated values, for example:

```powershell
python -m evaluation.rag --dataset evaluation/datasets/rag_cases.jsonl --chunk-sizes 700,1000,1400 --chunk-overlaps 100,180 --top-ks 4,8
```

That example evaluates 12 settings per question. RAG runs call the existing Groq model once per question and configuration. Use a small dataset or `--max-configurations N` for a limited run. A short delay is applied between requests, and recognizable rate-limit rejections receive one bounded retry by default; `--max-retries 0` disables retries.

RAG metrics use transparent supported equivalents rather than claiming the RAGAS package's judge-based scores:

- Answer correctness proxy: token Precision/Recall/F1 against the manually verified `reference_answer`.
- Context precision/recall proxy: exact coverage of manually annotated `evidence` phrases in retrieved chunks/context.
- Faithfulness: human claim review. Fill the emitted `faithfulness_supported_claims` and `faithfulness_total_claims` columns.
- Answer relevancy: human 0/1 review in `answer_relevant_0_or_1`.
- Hallucination prevention: for `answerable: false` cases, the report records whether the response used configured abstention language and flags responses without it. Human-review `unanswerable_hallucination_0_or_1` and `correct_abstention_0_or_1`; the phrase detector alone cannot recognize a fabricated claim followed by an abstention.

Automatic proxies are named as such in the CSV/JSON. No generated answer is used as ground truth. The unanswerable examples require `reference_verified: true` and a manually reviewed `answerable: false` label.

### Application latency

```powershell
python -m evaluation.performance --dataset evaluation/datasets/performance_template.jsonl
```

This exercises media preparation, transcription, summary, action/decision extraction, RAG setup/retrieval, and one chatbot answer. It reports transcription, summarization, extraction, retrieval, chatbot response, RAG setup, and end-to-end latency. This invokes the existing Groq/Sarvam services as selected by each dataset row; use short recordings and a small dataset.

## Results and manual review

Each completed run writes a timestamped JSON file and CSV in `evaluation/results/`. It also writes a manual-review CSV when human faithfulness or relevance scoring is needed. After filling review fields, rebuild the concise report and merge those human labels into the JSON/CSV metrics:

```powershell
python -m evaluation.report --results-dir evaluation/results
```

The report contains only recorded run metrics. Before the first run it states that no evaluation runs have been recorded; it does not invent scores. Keep evaluation inputs/results private if they contain sensitive meeting content. Do not commit API keys or confidential data.
