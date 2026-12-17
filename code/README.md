# FocusAdapt

Run commands from the project root. To reproduce the reported scores with Python 3.12 alone, see [output/README.md](../output/README.md).

## 1. Check the data

`data/{train,dev,test}` contains 56, 8 and 16 Wikipedia articles, respectively. Each split has articles, annotated facts and paired requests in JSON arrays. Article records include revision URLs and [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) attribution.

```bash
python code/collect_data.py
```

Add `--contact your@email.edu` to fetch the 80 original revisions into `runs/wiki/`. The submitted excerpts and labels were curated manually.

## 2. Regenerate summaries

Use Linux and a BF16 CUDA GPU. Models download on first use. Each generator writes to `runs/test/` and refuses to overwrite predictions.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.12.1 transformers==5.3.0 accelerate==1.13.0 sentencepiece==0.2.3 protobuf==7.37.0 matplotlib==3.11.0
python "code/simple baseline.py"
python code/strongV1.py
python code/strongV2.py
python code/Milestone3.py
python code/Milestone4.py
python code/prompts.py Hard
python code/prompts.py Soft
python code/prompts.py Hybrid
```

For a short run, add `--split dev --budget 150`. M3 samples its plan with seed 0 and can vary across GPUs. M4 generates one focus draft and selects source sentences. It was evaluated after the original Test results had been reviewed.

## 3. Optional prompt optimization

Table 4 uses the best of 24 saved strategies for Hard, 8 training articles for Soft and 56 for Hybrid. Hybrid combines its own vectors with the Hard strategy. Qwen3-4B stays frozen.

```bash
python code/optimize.py Hard
python code/optimize.py Soft
python code/optimize.py Hybrid
```

Hard runs a fresh five-round search. Soft and Hybrid train 32 vectors on the saved winning teacher pairs, weighted by exp(3J) normalized to mean one. Use `--rebuilt` with `prompts.py` to use the new files in `runs/`. The submission archive includes both original checkpoints in `code/weights/`. For a GitHub checkout, run the Soft and Hybrid training commands first. New runs may differ.
