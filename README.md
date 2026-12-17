# FocusAdapt

CIS 5300 final project, Fall 2026

For each Wikipedia article, we kept the token limit fixed and changed which section the reader wanted to hear more about. We measured how well the summaries covered that section and how much background information they kept.

## Files

- `data/` contains the articles, requests and annotated facts. We split the 80 articles into 56 for training, 8 for development and 16 for testing.
- `code/` contains the generation, training and evaluation scripts.
- `output/` contains predictions, gold labels and cached NLI and GLIDER scores.

## Evaluation

Run from the project root with Python 3.12. Scoring the saved predictions requires no GPU or additional packages.

```bash
python code/scoring.py --csv runs/test.csv
python code/scoring.py --split dev \
  --csv runs/dev.csv
```

The CSV files contain the results for Tables 2–5. Below are the test averages across budgets of 150, 250, 300 and 500 tokens.

| Metric | M3 | M4 |
|---|---:|---:|
| Focus coverage | 33.85% | 60.42% |
| Background coverage | 25.86% | 28.80% |
| E-FAS | 29.19% | 38.98% |
| Focus gain | 6.25 pp | 30.47 pp |
| Complete summaries | 61.72% | 100% |
| Decoded tokens | 1,327.62 | 139.05 |

M3 generates a plan and then writes the summary. M4 uses a short draft to select sentences from the article. We counted tokens from both stages of M3 and from the M4 draft.

## Generation

We used Qwen3-4B on Linux with a CUDA GPU that supports BF16.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.12.1 \
  transformers==5.3.0 accelerate==1.13.0 \
  sentencepiece==0.2.3 protobuf==7.37.0 \
  matplotlib==3.11.0
```

The following commands generate and score M4 summaries on the test set.

```bash
python code/Milestone4.py
python code/scoring.py --live --method M4 \
  --predictions runs/test/M4.jsonl
```

Add `--glider` for judge scores. All generators write to `runs/test/` by default. For a short run, add `--split dev --budget 150`.

```bash
python "code/simple baseline.py"
python code/strongV1.py
python code/strongV2.py
python code/Milestone3.py
python code/prompts.py Hard
python code/prompts.py Soft
python code/prompts.py Hybrid
```

The submission archive includes the Soft and Hybrid checkpoints in `code/weights/`. If you cloned the repository, run the corresponding training command before generation.

```bash
python code/optimize.py Soft
python code/optimize.py Hybrid
```

To rerun the hard prompt search, use `python code/optimize.py Hard` followed by `python code/prompts.py Hard --rebuilt`.

`python code/collect_data.py` checks the dataset. `python code/figure.py` plots Figure 2 from `runs/test.csv`.
