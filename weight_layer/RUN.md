# Reproducing the weight-layer results

Everything behind `RESULTS-weight-layer-20261201.md` and the preprint
(DOI [10.5281/zenodo.24709821](https://doi.org/10.5281/zenodo.24709821)) is in this directory:
scripts, the 120-item test set, both LoRA adapters for every seed in the tables, and the eval pack.

## What you need

- Python 3.12 with `torch` (2.11.0+cu128 here), `transformers` (4.44.2), `peft` (0.21.3),
  `safetensors`, `numpy`. GPU is not required; a 0.5B model runs on CPU, just slower.
- Base model: **Qwen/Qwen2.5-0.5B-Instruct**, pulled from the HF hub automatically.
  Override with `BASE_MODEL=/path/to/qwen2.5-0.5b` (that is what the queue scripts do when a
  local `models/qwen2.5-0.5b` directory exists).
- The data file `reason_test_sys_v6.jsonl` has 300 items; every run below uses `--limit 120`
  (the first 120, in file order).

## What "seed" means here

`seed1 / seed3 / seed4` in the tables are **three independently trained adapter pairs**
(`lora-vs1-r`+`lora-vs1-k`, `lora-vs3-*`, `lora-vs4-*`), not RNG seeds of decoding. Decoding is
greedy (`do_sample=False`), so `--seed 1` and `--seed 3` on the same pair give byte-identical
outputs — verified, 20/20 items identical. The `--seed` flag in `eval_m.py` only exists to fix the
RNG in the broken-loading paper, and is irrelevant here.

Each pair is two LoRA adapters at r=16, alpha=32 (scaling 2.0), 7 target modules: one trained on
the reasoning corpus (`-r`, explicit-step solutions), one on the knowledge corpus (`-k`, direct
answers). The model cards are the default PEFT template; the adapters themselves are shipped, so
nothing has to be retrained for these tables.

## 30-second sanity check

```
python rank_probe.py
```

Expected:

```
clean  名义秩 中位 32  有效秩90% 中位 10（均值 9.4）
dm     名义秩 中位 16  有效秩90% 中位 10（均值 9.7）
s2     名义秩 中位 32  有效秩90% 中位 10（均值 9.7）
2r = 32
```

The load-bearing number is the nominal rank: the clean sum keeps `2r = 32`, the cross-term merge
collapses to `r = 16`.

## Is the merged model really "just weights"?

```
python check_pure_weights.py --merged merged-s1
```

It reads `merge_recipe.json` from the merged directory and checks three things against the base
model: no adapter files in the directory; every tensor outside the 168 LoRA target modules is
bit-identical to base (122 tensors, `moved: 0`); and `merged - base` on the targets equals
`Σ n_i (α_i/r_i) B_iA_i`. On `merged-ab-s1` that last pass reads

```
[target] 168 modules, delta_max 0.00157, max |actual-expected| 0.000932
```

The residual is bf16 storage, not merge error: the increment is ~1.6e-3 and bf16's ulp at these
weight magnitudes is ~1e-4-1e-3, so stored weights cannot settle "exact" either way. What settles it
is behaviour — the materialised model and the peft-operator model at the same weight point emit the
same tokens (95.8 / 1.00, 119 of 120 outputs byte-identical).

## One evaluation, by hand

```
python eval_m.py --data reason_test_sys_v6.jsonl --limit 120 --tag my-run \
  --adapters lora-vs1-r,lora-vs1-k --weights 0.82,0.18 \
  --combo peftmat --cross_s 1.0 --max_new 256
```

`peftmat` sums `B_iA_i` weighted, then adds `s · Σ_{i≠j} √(w_i sc_i w_j sc_j) B_iA_j`:
`s` is the cross-term dose, `s=0` is the clean materialised merge, `s=1` is the peft
`combination_type="linear"` point. Other combos: `linear`, `ties`, `cat`, `fp32`, `cross`
(cross-only, clean term zeroed), `linfix`, `noise`.

Each run writes `eval-reason_sys_v6-<tag>.json` next to the scripts and prints:

```
RESULT <tag> 0.9170 (110/120)
MODE <tag> steps=1.00
```

`RESULT` is accuracy, `MODE steps` is the fraction of outputs containing an explicit step marker
(`第一步|步骤|首先|先算|拆成`).

## Table by table

| what | command |
|---|---|
| clean merge (96.7) | `--combo peftmat --cross_s 0.0` |
| dose sweep (96.4 → 65.0) | `--combo peftmat --cross_s 0.25 / 0.5 / 0.75 / 1.0 / 1.5 / 2.0` |
| negative dose (95.8 / 86.1) | `--combo peftmat --cross_s -0.5 / -1.0` |
| cross-only (90.3) | `--combo cross --cross_s 1.0` |
| magnitude control (84.2 / 70.3 / 87.2) | `--combo peftmat --cross_s 0.0 --weights 1.2579,0.2761` (×1.534), `1.7163,0.3767` (×2.093), `0.4658,0.1022` (×0.568) |
| prefill (96.1 / 89.4 / 88.6) | add `--prefill "第一步："` / `"答"` / `"答案："` at `--cross_s 1.0` |
| materialised merge (95.8) | `python merge_ab.py --adapters lora-vs1-r,lora-vs1-k --n 0.82,0.18 --out merged-s1` then `python eval_merged.py --model merged-s1 --limit 120` |
| the (n1,n2) plane | `queue_ours.py` / `queue_ours2.py` (vary `--weights` only, cross term stays 0) |

`queue_diff.py`, `queue_diff2.py`, `queue_prefill_dm.py`, `queue_ours.py`, `queue_ours2.py` are the
batch drivers actually used: they loop over the three pairs, three at a time, skip cells whose
`eval-*.json` already exists, and append one line per cell to their `.log`.

Rough cost: measured 40 items in 304 s on an RTX 5060 laptop, model load included — so a 120-item
cell is about 13-15 minutes single-stream, and the three pairs in parallel (as the queue scripts do)
fit in 8 GB. Budget an evening for the whole dose sweep, not a coffee break.

## Expected numbers (120 items, greedy)

| cell | seed1 / seed3 / seed4 | mean | steps |
|---|---|---|---|
| base, no adapter | — | 75.8 | 1.00 |
| clean merge | 95.8 / 96.7 / 97.5 | 96.7 | 1.00 |
| +0.5 cross | 91.7 / 96.7 / 94.2 | 94.2 | 0.93 |
| +1.0 cross (peft linear) | 71.7 / 77.5 / 81.7 | 77.0 | 0.31 |
| +2.0 cross | 70.8 / 50.0 / 74.2 | 65.0 | 0.00 |
| cross-only | 90.0 / 89.2 / 91.7 | 90.3 | 0.00 |
| magnitude-matched, no cross (s=1 norm) | 79.2 / 94.2 / 79.2 | 84.2 | 0.45 |
| +1.0 cross, prefilled "第一步：" | 95.8 / 95.0 / 97.5 | 96.1 | 1.00 |
| +1.0 cross, prefilled "答案：" | 88.3 / 86.7 / 90.8 | 88.6 | 0.00 |

## Caveats

- These numbers come from one machine with the versions above, bf16 CUDA. A different GPU or
  library version can move a cell by a point or two; the 19-point prefill gap and the 32/16 rank
  split are far outside that.
- The 1.5B comparison in the top-level README uses a different adapter set (`lora-vs15-s*`, 70 MB
  each) that is **not** shipped here — that section is background, not part of this preprint.
- `--max_new` matters: the merged cells were run at 256, the default in `eval_m.py` is 128. Use 256
  when comparing against the tables.
