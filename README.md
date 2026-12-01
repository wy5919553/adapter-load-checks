# adapter-load-checks

Three small checkers for one question: **is the adapter you think you are running the adapter
that is actually running?**

None of these are new methods. They are checks that belong in front of any merge / finetune
evaluation. They exist because the failure they catch does not announce itself: the model runs,
the score looks normal, and the weights were never installed.

## What the failure looks like

`PeftModel.from_pretrained(model, path)` where `model` is already a `PeftModel` does not attach a
second adapter — it wraps the wrapper, so every state-dict key gains an extra `base_model.model.`
prefix and nothing matches. Loading proceeds with `strict=False`, the keys are skipped, and the
new adapter stays at its **initialisation**: `lora_B = 0` and `lora_A` **random**.

Two consequences:

- the adapter is a no-op: switching to it and comparing logits against `disable_adapter()` gives
  a max absolute difference of `0.0e+00`;
- it is not even the same no-op twice. The random `A` is drawn fresh in every process, so the
  same script on the same files builds a *different* model each run. Any score measured on that
  path is one sample, not a measurement.

The only signal is a single `UserWarning` listing the missing keys, which is easy to miss in a
batch log.

`repro_random_init_leak.py` (in the paper's repository) demonstrates both points in about 30 s
on CPU, with no downloads.

## The three tools

### 1. `preflight.py` — static gate, seconds, no model load

Checks, per adapter: files present and readable, declared base model matches the one you pass,
structure fits the base (doubled prefixes, layer indices past `num_hidden_layers`, tensor shapes
that match neither `hidden_size` nor `intermediate_size`, target modules that do not exist in
this architecture), delta norm (no-op detection), optional card reconciliation, and which adapter
carries the largest weight.

```bash
python preflight.py --base models/qwen2.5-0.5b \
  --adapters lora-a,lora-b --weights 0.5,0.5 --cards cards
```

Exit: `0` GO, `1` NO-GO, `2` bad arguments.

### 2. `installed_check.py` — did it load? one model load, ~40 s

Compares, per adapter, the Frobenius norm of `lora_B` **in the file** against the norm
**in the model that was actually built**, plus a per-module comparison so a partial load cannot
hide behind a matching total.

- `file_B > 0`, `loaded_B == 0` → `FAIL` (not installed)
- `file_B ≈ 0` → `NOOP` (the file itself carries no update)
- both non-zero and equal → `PASS`

```bash
python installed_check.py --base models/qwen2.5-0.5b \
  --adapters lora-a,lora-b --weights 0.5,0.5 --json check.json

# reproduce the broken path on purpose
python installed_check.py ... --sloppy

# 7B on an 8 GB card
python installed_check.py ... --load_4bit
```

Exit: `0` PASS, `1` FAIL/NOOP, `2` missing input.

Every path is an example: `--base` must be a local model directory (containing `config.json`) and
`--adapters` must point at adapter directories you already have. Nothing here downloads anything —
a path that does not exist fails in a second with exit code 2 instead of being looked up on the Hub.

### 3. `make_card.py` + `verify_card.py` — accounting for what norms cannot see

The scale `s = α/r` is applied at forward time, so it never appears in `lora_B`'s norm. Changing
`alpha` is invisible to any norm check. So record it once, then reconcile:

```bash
python make_card.py --adapter lora-b --cards cards       # at publish time
python verify_card.py --adapter lora-b --card cards/lora-b.json   # before every run
```

`verify_card` reports `MATCH` / `MISMATCH` and names the difference.

## Five-minute walkthrough

Swap in your own local model directory (one containing `config.json`) and two adapter directories
(each containing `adapter_config.json` and `adapter_model.safetensors`) — any small model will do.

```bash
python preflight.py --base models/my-model --adapters a,b --weights 0.5,0.5
python installed_check.py --base models/my-model --adapters a,b --weights 0.5,0.5
python installed_check.py --base models/my-model --adapters a,b --weights 0.5,0.5 --sloppy
```

Expected for the second: `PASS`, with matching norms per adapter. For the third: `FAIL`, with the
second adapter's loaded norm at `0.0000`. `check-good.json` and `check-broken.json` are two
recorded runs.

## What these tools do not catch

- Whether the weights are *good* — only whether they are *there* and *unchanged*.
- The mixing ratio of a merged adapter (the merged norm is reported, not validated).
- Anything that happens during generation.
- A tampered card as well as a tampered adapter (the card has no signature).

## Why a score will not tell you

On a Qwen2.5-0.5B pair, the same broken load was invisible at one mixing weight and obvious at
another (89.2 → 87.5 versus 89.2 → 42.8). But even the "obvious" case is mostly the *adapter
being needed at that weight*, not the load error: replacing the dropped adapter with an all-zero
file gives 48.3, and the difference between "zeroed" and "dropped" is 3.3 points
(bootstrap 95% CI [−4.2, +10.8], i.e. indistinguishable from zero).

So the practical statement is narrower and more useful: **a score cannot separate "the load
broke" from "this adapter was never useful"**. Norms and structural checks can.

On a 7B model in 4-bit, the same broken load dropped the second adapter on all 196 modules while
the score moved from 0.950 to 0.900 — the task was already at that model's ceiling.

## One honest note

While building `installed_check`, the load loop was written wrong twice in the same way — both
branches nested through `from_pretrained`, so the checker itself was dropping the second adapter
while reporting `FAIL` and looking plausible. That is the point of the tool: this is the failure
you get by default, not the one you get by being careless.

## 2026-11-27 update: the merge itself, not just the load

The load check above catches an adapter that never arrived. There is a second, quieter way to measure
something other than what you think: the merge operator.

peft's `add_weighted_adapter(..., combination_type="linear")` builds

```
A_new = Σ_i sqrt(w_i·s_i)·A_i ,  B_new = Σ_i sqrt(w_i·s_i)·B_i ,  s_i = alpha_i/r_i
```

so the delta it applies at forward time is

```
Σ_i w_i·s_i·B_i·A_i                        the weighted sum you asked for
+ Σ_{i≠j} sqrt(w_i s_i) sqrt(w_j s_j)·B_i·A_j    cross terms — absent from a materialised merge
```

`cross_term.py` reads two adapter directories and reports `||cross||/||target||` per module, without
loading a model (seconds, CPU):

```bash
python cross_term.py --adapters a,b --scan 0.05 0.95 0.05
```

At the 0.18 mixing weight on a Qwen2.5-0.5B pair that ratio is **0.55**; it peaks near 1.03 at w=0.60.

What it did to the score, same weights / same 120 items / same seeds, sys prompt:

| | 0.18 | 0.60 | 0.75 |
|---|---|---|---|
| materialised weighted sum | 96.7 | 89.7 | 90.0 |
| peft `linear` | 85.1 | 89.7 | 90.1 |

At 0.18 the gap is 11.6 points; at 0.60 there is none, although the cross term is twice as large there.
The gap is not a precision effect — carrying the same algebra out in fp32 changes nothing (85.1 both
ways) — and it is not the low-rank forward path either: materialising `target + cross` into the weights
reproduces the drop (71.7 / 77.5 / 81.7 on the three seeds that flip).

The mechanism is a mode switch. On this prompt the model normally writes its steps and scores ~96;
the altered delta pushes it into answering directly, which scores ~69. Across 66 runs at this weight,
`accuracy = 68.6 + 27.3 × step_rate`, R² = 0.92. Same weights, same prompt, a different mode mix,
and the difference lands entirely in the score.

Two honest limits:

- A large cross-term ratio does not imply a lower score. At 1.5B, same weight point, the same merge
  costs 1.1 points — that model is already answering directly there, so there is no boundary nearby.
- So the useful output is not "use the materialised merge". It is: **run the same weights through both
  operators once, and treat any weight point whose two readings disagree by more than noise as an
  interval, not a number.** Cheapest instance of that rule in this repo.

## License

MIT.

## 2026-11-26 update

We added three things:

- `evallint/` — an audit checker for *existing* evaluation result files. It does not load a model; it reads the JSON and reports five checks (scoring extractor, answer-mode/style, train-set overlap, fidelity, template placeholders) with a verdict and a responsibility label. 976 historical outputs are in `docs/`.
- `verify_install.py` — compares a mounted run against an un-mounted base reference question by question. If the two are byte-identical, the adapter was probably never installed.
- `docs/` — the second paper draft (`第二篇-成稿-20261126.md`) and the 2026-11-26 per-experiment results (entry-point pinning, format differential, template probe).

## Weight-layer reasoning-trace collapse (2026-12-01)

Preprint: **权重层的推理轨迹消失：伪秩、剂量与入口**
DOI: [10.5281/zenodo.24709821](https://doi.org/10.5281/zenodo.24709821)

Claim: without any training, merging two LoRA adapters at the factor level (the operator that sums
A's and B's separately, as peft does in `combination_type="linear"`) collapses the rank of the merged
increment from 2r to r and pushes the model from "write the steps" to "emit a bare number", while the
answers stay largely correct. Matrix-level addition keeps 2r and does not.

What is in `weight_layer/`:

| file | what it does |
|---|---|
| `RUN.md` | how to reproduce every table: environment, exact commands, expected numbers, cost |
| `eval_m.py` | the evaluator: base + adapters, apply a merge operator, generate greedily, grade |
| `metrics/` | grading packs (`--pack arithmetic`) used by `eval_m.py` |
| `watch_probe.py` | post-run check that the merge actually took (reads the eval JSON) |
| `check_pure_weights.py` | is the materialised model really "just weights": no adapter files, non-target tensors bit-identical, target deltas equal the weighted sum |
| `reason_test_sys_v6.jsonl` | the 300-item arithmetic set; every result uses the first 120 (`--limit 120`) |
| `lora-vs1-*`, `lora-vs3-*`, `lora-vs4-*` | the adapters: three separately trained pairs (`-r` reasoning, `-k` knowledge, r=16) |
| `merge_ab.py` | matrix-level merge: W += sum n_i (alpha_i/r_i) B_i A_i (no factor summation, no cross terms) |
| `eval_merged.py` | evaluate a fully merged model directory against the same 120-item arithmetic set |
| `queue_diff.py` / `queue_diff2.py` | dose sweep over the cross-term coefficient, and the magnitude-matched control |
| `queue_prefill_dm.py` | pinning the first generated token ("第一步：") versus control prefixes |
| `queue_ours.py` / `queue_ours2.py` | the same plane once the two coefficients are varied instead of the cross term |
| `rank_probe.py` | singular-value spectrum of the increment: nominal rank, effective rank, tail energy |
| `make_fig_true_fake.py` | figure 1 (spectrum + behaviour) |
| `train_diff.py` | the two-branch form of the same weights (no learnable gains): s=0 must reproduce the materialised cell, so use it as a wiring check, not an experiment |
| `RESULTS-weight-layer-20261201.md` | all numbers behind the preprint |
| `paper-weight-layer-v1.pdf` | the preprint as uploaded |

Headline numbers: clean merge 96.7, factor-level 77.0, pure cross-term 90.3, magnitude-matched
control 84.2, pinning the first token 96.1 (vs 88-89 for other prefixes).
