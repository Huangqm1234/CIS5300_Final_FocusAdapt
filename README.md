# FocusAdapt

Run the commands from the directory containing this README. Python 3.12 is sufficient to score the submitted outputs.

## Files

- `data/{train,dev,test}/` contains 56, 8 and 16 Wikipedia articles, respectively, plus facts and paired requests. `requests_all.jsonl` adds budgets 300 and 500 to the original 150 and 250. Each article retains its revision, attribution and [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) license.
- `code/` contains the entry points below. `early/` holds earlier experiments. `final_project_M3/` implements the baselines, planning and FocusAdapt-V2. `final_project_M4/` contains soft, hard and hybrid optimization, Qwen-guided extraction and analysis.
- `output/{dev,test}/` contains one prediction file per method, `gold.jsonl` with annotated facts and `evidence/` with NLI probabilities and available GLIDER ratings. Match requests by `request_id` and facts by `doc_id` and `topic_id`.

## 1. Score the submitted predictions

```bash
python code/evaluate.py --method M4
python code/evaluate.py --csv runs/test.csv
python code/evaluate.py --split dev --csv runs/dev.csv
```

The scorer checks input hashes and recomputes coverage, structure, focus swaps and J. The CSV includes valid judge counts. Missing ratings are excluded. E-FAS is computed within each pair before averaging across articles and budgets.

| Test macro | FEC | BEC | E-FAS | EG | Complete | J | Decoded tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| M3 | .3385 | .2586 | .2565 | .0625 | .6172 | .2704 | 1327.62 |
| M4 | .6042 | .2880 | .3384 | .3047 | 1.0000 | .4606 | 139.05 |

`C2-56-Orig` was the original Dev-selected hybrid. `M4` denotes the later Qwen-guided extraction method, evaluated on the previously used splits. `lead` is its extraction-only control.

## 2. Generate and rescore

Use Linux, curl and one BF16 CUDA GPU. We tested on a 48 GB RTX A6000. Downloads use pinned Hugging Face revisions.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r code/requirements.txt
python code/final_project_M4/download.py
python code/generate.py --method M4 --output runs/M4.jsonl
python code/evaluate.py --method M4 --live --predictions runs/M4.jsonl
```

For a baseline, substitute `Simple`, `Strong_V1`, `Strong_V2` or `M3` and use a new output file. Add `--budget 150` to both commands for a short run. Fresh GLIDER evaluation is optional and slow.

```bash
(cd code/final_project_M4 && PYTHONPATH=..:. python -m phase4.fetch)
python code/evaluate.py --method M4 --live --glider --csv runs/judge.csv
```

## 3. Reproduce extensions

The full submission includes the original prompt checkpoints. For a GitHub checkout, first unpack the separate weights archive at the project root. M4 and the four baselines need no learned prompts.

```bash
python code/generate.py --method C2-56-Orig --output runs/hybrid.jsonl
python code/evaluate.py --method C2-56-Orig --live --predictions runs/hybrid.jsonl
python code/final_project_M4/phase7/figures/draw.py
```

To rebuild soft prompts from the supplied teacher summaries, use `python code/train.py --size 56` (also `32` or `Orig`) and add `--rebuilt` to generation. GPU retraining can change the weights. To repeat hard prompt search, run `(cd code/final_project_M4 && PYTHONPATH=..:. python -m phase4.hard)`.
