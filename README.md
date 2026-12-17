# FocusAdapt

FocusAdapt summarizes a Wikipedia article under a token limit, emphasizing the user's chosen topic while preserving essential background facts.

- `data/` contains 56 train, 8 dev and 16 test articles, paired requests and annotated facts.
- `code/` contains the generators, prompt optimization and evaluation scripts.
- `output/` contains Dev and Test predictions, gold labels and cached NLI and GLIDER scores.

## Reproduce the report

Run from the project root with Python 3.12. Scoring saved predictions requires no GPU or extra packages.

```bash
python code/collect_data.py
python code/scoring.py --csv runs/test.csv
python code/scoring.py --split dev --csv runs/dev.csv
```

The CSVs cover Tables 2–5. E-FAS averages the harmonic mean of FEC and BEC across four budgets. Missing judge scores are excluded.

| Test average | FEC | BEC | E-FAS | EG | Complete | Decoded tokens |
|---|---:|---:|---:|---:|---:|---:|
| M3 | 33.85% | 25.86% | 29.19% | 6.25 pp | 61.72% | 1,327.62 |
| M4 | 60.42% | 28.80% | 38.98% | 30.47 pp | 100% | 139.05 |

M3 counts planning tokens. M4 generates one focus draft and selects source sentences. M4 was evaluated after reviewing earlier Test results.

## Generate and score new summaries

Use Linux and a BF16 CUDA GPU. Models download on first use.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.12.1 transformers==5.3.0 accelerate==1.13.0 sentencepiece==0.2.3 protobuf==7.37.0 matplotlib==3.11.0
python code/Milestone4.py
python code/scoring.py --live --method M4 --predictions runs/test/M4.jsonl
```

Add `--glider` for judge scores. Run `python code/figure.py` after creating `runs/test.csv` to reproduce Figure 2.

Other generators use the same defaults. For a quick run, add `--split dev --budget 150`.

```bash
python "code/simple baseline.py"
python code/strongV1.py
python code/strongV2.py
python code/Milestone3.py
python code/prompts.py Hard
```

The submission archive includes Soft and Hybrid weights. **GitHub users** must first run `python code/optimize.py Soft` and `python code/optimize.py Hybrid`.

```bash
python code/prompts.py Soft
python code/prompts.py Hybrid
```

To repeat the hard prompt search, run `python code/optimize.py Hard`. Add `--rebuilt` to `prompts.py` to use rebuilt artifacts. New runs may vary.
