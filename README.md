# FocusAdapt

Run from the project root. These five methods use frozen Qwen3-4B and need no project-specific weights.

## Files

- `data/{train,dev,test}/` holds 56, 8 and 16 articles, respectively. Each split contains three JSON arrays in `articles.json`, `facts.json` and `requests.json`. Paired requests use budgets of 150, 250, 300 and 500 tokens. Article records include Wikipedia revisions and [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) attribution.
- `code/` contains the five generators below and `scoring.py`. The generators share the data loader and Qwen runner in `strongV1.py`.
- `output/{dev,test}/` contains predictions by method, `gold.jsonl` and cached NLI and GLIDER evidence. Match predictions by `request_id` and facts by `doc_id` and `topic_id`.

## 1. Score the submitted predictions

Python 3.12 alone suffices. The scorer verifies the inputs and recomputes metrics from saved evidence. CSV files include per-budget results and counts of valid judge ratings. Missing ratings are excluded.

```bash
python code/scoring.py --csv runs/test.csv
python code/scoring.py --split dev --csv runs/dev.csv
```

| Test macro | FEC | BEC | E-FAS | EG | Complete | J | Decoded tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| Simple | .1667 | .2082 | .1401 | .0078 | 1.0000 | .2724 | 147.19 |
| Strong V1 | .5404 | .1531 | .1852 | .3750 | .0156 | .2082 | 262.58 |
| Strong V2 | .2669 | .2686 | .2096 | −.0156 | .3281 | .1657 | 289.71 |
| M3 | .3385 | .2586 | .2565 | .0625 | .6172 | .2704 | 1327.62 |
| M4 | .6042 | .2880 | .3384 | .3047 | 1.0000 | .4606 | 139.05 |

J = 0.5 × E-FAS + 0.3 × EG + 0.2 × completeness, computed per focus pair then averaged over articles and budgets. Decoded tokens include M3 planning. M4 generates a focus draft once and selects source sentences for the displayed answer. M4 was evaluated on previously used splits.

## 2. Regenerate and evaluate

Use Linux and a BF16 CUDA GPU. We tested on a 48 GB RTX A6000. Models download on first use. Each generator writes a new file. M3 samples its plan with seed 0. Its original Test runs used A40 and L40 GPUs. Regeneration can vary across environments, so use the submitted outputs for the exact scores above.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.12.1 transformers==5.3.0 accelerate==1.13.0 sentencepiece==0.2.3 protobuf==7.37.0
python "code/simple baseline.py"
python code/strongV1.py
python code/strongV2.py
python code/Milestone3.py
python code/Milestone4.py
for m in Simple Strong_V1 Strong_V2 M3 M4; do
  python code/scoring.py --live --method "$m" --predictions "runs/test/$m.jsonl" --csv "runs/$m.csv"
done
```

Add `--glider` to live scoring for fresh judge ratings. For a quick Dev run use the same split and budget in both commands.

```bash
python code/Milestone4.py --split dev --budget 150
python code/scoring.py --live --split dev --budget 150 --method M4 --predictions runs/dev/M4_150.jsonl
```
