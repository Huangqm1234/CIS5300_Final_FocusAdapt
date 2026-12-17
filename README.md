# FocusAdapt

FocusAdapt summarizes a Wikipedia article within a token limit. It gives the reader’s chosen topic more detail while keeping essential background facts.

## Check the results

Open a terminal in the folder containing this README. Run this command with Python 3.12.

```bash
python code/scoring.py
```

This scores all eight methods using saved predictions. No GPU or extra packages are needed.

| Test average | M3 | M4 |
|---|---:|---:|
| Focus coverage | 33.85% | 60.42% |
| Background coverage | 25.86% | 28.80% |
| Balance (E-FAS) | 29.19% | 38.98% |
| Focus gain (EG) | 6.25 pp | 30.47 pp |
| Complete summaries | 61.72% | 100% |
| Decoded tokens | 1,327.62 | 139.05 |

M3 writes a plan before summarizing. M4 drafts the focus section once, then selects sentences from the article. The token counts include M3’s plan and M4’s draft.

These commands export the scores for Tables 2–5.

```bash
python code/scoring.py --csv runs/test.csv
python code/scoring.py --split dev \
  --csv runs/dev.csv
```

## Project files

- `data/` — 56 training, 8 dev and 16 test articles, requests and facts.
- `code/` — generation, optimization and scoring scripts.
- `output/` — saved predictions, gold labels and evaluation scores.
- `runs/` — new results created by your commands.

## Generate new summaries

Use Linux and a CUDA GPU with BF16 support. Models download on first use.

### 1. Install dependencies

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.12.1 \
  transformers==5.3.0 accelerate==1.13.0 \
  sentencepiece==0.2.3 protobuf==7.37.0 \
  matplotlib==3.11.0
```

### 2. Run and score M4

```bash
python code/Milestone4.py
python code/scoring.py --live --method M4 \
  --predictions runs/test/M4.jsonl
```

Add `--glider` to the scoring command for LLM judge scores.

### 3. Try another method

Choose one command. Add `--split dev --budget 150` for a short run.

```bash
python "code/simple baseline.py"
python code/strongV1.py
python code/strongV2.py
python code/Milestone3.py
python code/prompts.py Hard
python code/prompts.py Soft
python code/prompts.py Hybrid
```

**Soft and Hybrid** use the weights included in the submission archive. If you cloned the GitHub repository, train the method you need first.

```bash
python code/optimize.py Soft
python code/optimize.py Hybrid
```

## Other commands

- Check the dataset with `python code/collect_data.py`.
- Recreate Figure 2 with `python code/figure.py` after exporting `runs/test.csv`.
- Repeat the prompt search with `python code/optimize.py Hard`, then run `python code/prompts.py Hard --rebuilt`.
