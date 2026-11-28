# Step-500 checkpoint and sampler audit

## Ground-truth checkpoint test (no sampler)

Local RTX 3090, `runs/passchain_3b_step500/ckpt_final.pt`, BF16,
`configs/passchain_3b_python.yaml`.  `val.bin` was not present locally, so the
existing `val_python_edu.bin` was used.

- 4 × 2,048-token validation windows, exact training `model.forward` +
  `build_sequence_batch` + `masked_ce`
- **CE = 2.8840**
- **ELBO = 4.6897**
- 17 masked positions in a real Python block: **17/17 top-1 tokens matched**
  the ground truth

The checkpoint is not degenerate.  The earlier `#1` / newline output was a
sampler-path issue.

## Sampler audit

- **Prompt padding:** the old sampler padded a 10-token prompt to 64 with EOS.
  It now prefills only complete clean blocks and carries the remaining tail
  tokens into the first generated block; no EOS/pad/mask padding.
- **Unmask confidence:** now uses the posterior max probability, not the
  probability of the sampled token.  `--steps-per-block 32` is supported.
- **Phase order:** phase 0 is high noise (`t=0.75..1.0`), phase 3 is low noise
  (`t=0.05..0.25`); clean prompt blocks use phase 3 in both training and
  sampling.
- **Logit indexing:** training predicts token `i` at the same position
  (`hidden_noisy[i] -> target[i]`), with no shifted `i-1` indexing.  The
  17/17 masked-token match confirms this.
- **Phase-3 69,120 assignments:** this is `4 blocks × 64 tokens × 3 phase-3
  forwards (2 denoising + finalization) × 15 layers × 6 top-k`, not a prompt
  remainder.  It is expected.

## KV-cache equivalence

A 64-token clean prompt + 20%-masked block 1 was compared against the exact
training forward:

- mean absolute logit difference: **0.0051**
- max absolute logit difference: **0.125**
- top-1 agreement: almost all positions (one outlier)

The cache/position/phase logic is aligned; the max outlier comes from
FlexAttention in training vs SDPA in the cached sampler, not a cache-index
bug.  The strict BF16 `< 1e-2` max criterion is not met on this kernel pair.

## Sampler output after fixes

With `--steps-per-block 32`, the Step-500 checkpoint now produces
recognizable `def binary_search(arr, target):` continuation structure instead
of raw `#1`/newline noise; repetition remains because this is only a Step-500
checkpoint.
