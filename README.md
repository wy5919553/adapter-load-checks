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

## License

MIT.
