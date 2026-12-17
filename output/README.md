# Reproduce the results

Run from the project root with Python 3.12. Each split includes predictions by method, `gold.jsonl` and cached NLI and GLIDER evidence. The scorer checks input hashes and recomputes the metrics.

```bash
python code/scoring.py --csv runs/test.csv
python code/scoring.py --split dev --csv runs/dev.csv
```

The CSV files cover Tables 2–5. For Figure 2, install Matplotlib and run `python code/figure.py` after scoring Test.

| Test macro | FEC | BEC | E-FAS | EG | Complete | Decoded |
|---|---:|---:|---:|---:|---:|---:|
| Simple | .1667 | .2082 | .1843 | .0078 | 1.0000 | 147.19 |
| Strong V1 | .5404 | .1531 | .2375 | .3750 | .0156 | 262.58 |
| Strong V2 | .2669 | .2686 | .2675 | −.0156 | .3281 | 289.71 |
| M3 | .3385 | .2586 | .2919 | .0625 | .6172 | 1327.62 |
| Hard | .2500 | .2446 | .2467 | −.0182 | .6641 | 236.45 |
| Soft | .2526 | .2396 | .2448 | .0469 | .7031 | 229.93 |
| Hybrid | .2409 | .2499 | .2452 | .0000 | .6641 | 227.83 |
| M4 (Guided) | .6042 | .2880 | .3898 | .3047 | 1.0000 | 139.05 |

Multiply coverage, EG and budget ratios by 100 for the paper. TG is already in percentage points. Blank judge scores have zero valid observations and are excluded from averages.

E-FAS takes the harmonic mean of FEC and BEC within each budget, then averages the four scores. The search score J uses the harmonic mean H within each focus pair, with J = 0.5H + 0.3EG + 0.2 completeness.

For [regenerated predictions](../code/README.md), run fresh NLI scoring as below. Add `--glider` for judge metrics.

```bash
python code/scoring.py --live --method M4 --predictions runs/test/M4.jsonl --csv runs/new.csv
```
