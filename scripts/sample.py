#!/usr/bin/env python
"""Local BF16 PassChain block-diffusion sampler (RTX 3090 friendly)."""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections import Counter
from typing import List, Tuple

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from passchain.config import DiffConfig
from passchain.inference import BlockDiffusionEngine, ResidentProvider
from passchain.model import DiffusionTransformer
from passchain.training import load_yaml_config


def phase_for_step(step: int, steps_per_block: int) -> int:
    """Map denoising steps cleanly onto PassChain's four phase routers."""
    return min(3, (step * 4) // max(steps_per_block, 1))


def token_distribution(logits: torch.Tensor, temperature: float, top_p: float):
    """Return (sampled token ids, confidence) for logits (1, T, V)."""
    x = logits[0].float()
    if temperature <= 0:
        probs = torch.softmax(x, dim=-1)
        pred = probs.argmax(dim=-1)
        conf = probs.gather(-1, pred[:, None]).squeeze(-1)
        return pred, conf
    probs = torch.softmax(x / temperature, dim=-1)
    if top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, dim=-1, descending=True)
        cumulative = sorted_probs.cumsum(dim=-1)
        keep = (cumulative - sorted_probs) < top_p
        # Always keep the most likely token.
        keep[..., 0] = True
        sorted_probs = sorted_probs * keep
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        probs = torch.zeros_like(probs).scatter(-1, sorted_idx, sorted_probs)
    pred = torch.multinomial(probs, num_samples=1).squeeze(-1)
    # Unmask by posterior confidence, not by the sampled token's probability.
    conf = probs.max(dim=-1).values
    return pred, conf


@torch.no_grad()
def sample_blocks(engine: BlockDiffusionEngine, cfg: DiffConfig,
                  n_blocks: int, steps_per_block: int, temperature: float,
                  top_p: float, seed: int, prompt_tail: torch.Tensor,
                  prompt_blocks: int) -> Tuple[torch.Tensor, Counter]:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    bs = cfg.block_size
    generated: List[torch.Tensor] = []
    phase_steps: Counter = Counter()
    for b in range(n_blocks):
        block_idx = prompt_blocks + b
        pos_start = block_idx * bs
        xt = torch.full((1, bs), cfg.mask_token_id, dtype=torch.long, device=engine.device)
        known = torch.zeros(bs, dtype=torch.bool, device=engine.device)
        if b == 0 and prompt_tail.numel():
            tail = prompt_tail[:bs]
            xt[0, : tail.numel()] = tail
            known[: tail.numel()] = True
        last_pred = None
        last_conf = None
        for s in range(steps_per_block):
            phase = phase_for_step(s, steps_per_block)
            phase_steps[phase] += 1
            logits, _ = engine._forward_block(
                xt, phase=phase, pos_start=pos_start, return_kv=False, next_spec=None,
            )
            pred, conf = token_distribution(logits, temperature, top_p)
            last_pred, last_conf = pred, conf
            target_known = int(round(bs * (s + 1) / max(steps_per_block, 1)))
            n_to = max(0, target_known - int(known.sum()))
            if n_to:
                scores = conf.masked_fill(known, -float("inf"))
                order = torch.argsort(scores, descending=True, stable=True)
                choose = order[:n_to]
                xt[0, choose] = pred[choose]
                known[choose] = True
        if not bool(known.all()):
            # Guarantee a complete block even for awkward step counts.
            scores = last_conf.masked_fill(known, -float("inf"))
            order = torch.argsort(scores, descending=True, stable=True)
            choose = order[: int((~known).sum())]
            xt[0, choose] = last_pred[choose]
            known[choose] = True
        # Finalization forward: append this clean block's K/V to the cache.
        _, kv = engine._forward_block(
            xt, phase=3, pos_start=pos_start, return_kv=True, next_spec=None,
        )
        engine._append_cache(kv)
        generated.append(xt[0].clone())
    return (torch.cat(generated, dim=0) if generated else torch.empty(0, dtype=torch.long,
                                                                    device=engine.device)), phase_steps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/passchain_3b_python.yaml")
    ap.add_argument("--ckpt", default="runs/passchain_3b_step500/ckpt_final.pt")
    ap.add_argument("--prompt", default="def binary_search(arr, target):\n")
    ap.add_argument("--blocks", type=int, default=4, help="number of 64-token blocks to generate")
    ap.add_argument("--steps-per-block", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tokenizer", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    if not os.path.exists(args.ckpt):
        raise SystemExit(f"checkpoint not found: {args.ckpt}")
    device = torch.device(args.device)
    if device.type != "cuda":
        raise SystemExit("BF16 sampler expects --device cuda")
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True

    cfg, _, _ = load_yaml_config(args.config)
    cfg.fp8 = False  # no torchao training wrapper for this local sampler
    print(
        f"[sample] config={args.config} layout={cfg.layout} seq={cfg.seq_len} "
        f"blocks={cfg.n_blocks} ckpt={args.ckpt}",
        flush=True,
    )

    # Use tokenizers directly: this avoids importing transformers (and its
    # huggingface-hub version gate) for a standalone local sampler.
    from tokenizers import Tokenizer

    tok = Tokenizer.from_pretrained(args.tokenizer)
    eos = int(tok.token_to_id("<|endoftext|>") or 0)
    ids_list = tok.encode(args.prompt, add_special_tokens=False).ids
    if not ids_list:
        ids_list = [eos]
    bs = cfg.block_size
    n_full = len(ids_list) // bs
    full_ids = torch.tensor([ids_list[: n_full * bs]], dtype=torch.long, device=device)
    prompt_tail = torch.tensor(ids_list[n_full * bs :], dtype=torch.long, device=device)
    print(
        f"[sample] prompt tokens={len(ids_list)} "
        f"({n_full} full clean blocks + {prompt_tail.numel()} tail tokens; no padding)",
        flush=True,
    )

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = DiffusionTransformer(cfg)
    missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
    if missing or unexpected:
        print(f"[sample] state load: missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    model = model.to(device=device, dtype=torch.bfloat16).eval()
    print(f"[sample] model loaded BF16 on {device}", flush=True)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    provider = ResidentProvider(model, cfg)
    engine = BlockDiffusionEngine(model, cfg, provider, str(device))
    if n_full:
        engine.prefill(full_ids)
    engine.expert_hits.zero_()
    engine.record_expert_stats = True

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    generated, phase_steps = sample_blocks(
        engine, cfg, args.blocks, args.steps_per_block,
        args.temperature, args.top_p, args.seed,
        prompt_tail, n_full,
    )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    prompt_tail_len = int(prompt_tail.numel())
    completion_ids = generated[prompt_tail_len:] if prompt_tail_len else generated
    n_gen = completion_ids.numel()
    tok_s = n_gen / max(elapsed, 1e-9)
    peak = torch.cuda.max_memory_allocated() / 1e9

    completion = tok.decode(completion_ids.tolist(), skip_special_tokens=False)
    print("\n=== prompt ===")
    print(args.prompt, end="" if args.prompt.endswith("\n") else "\n")
    print("=== completion ===")
    print(completion)
    print("=== telemetry ===")
    print(f"generated_tokens={n_gen} blocks={args.blocks} steps_per_block={args.steps_per_block}")
    print(f"phase_steps={dict(sorted(phase_steps.items()))}")
    print(f"peak_vram_GB={peak:.2f}  generation_s={elapsed:.3f}  tok/s={tok_s:.2f}")
    print("phase windows / active experts:")
    hits = engine.expert_hits.detach().cpu()
    for p, start in enumerate(cfg.window_starts):
        active = (hits[:, p] > 0)
        per_layer = active.sum(dim=-1)
        print(
            f"  phase {p}: window {start}..{start + cfg.experts_per_phase - 1} "
            f"active/layer mean={per_layer.float().mean():.1f} "
            f"total_active_slots={int(active.sum())} "
            f"assignments={int(hits[:, p].sum())}"
        )
    print(f"  configured active slots (16/layer x {cfg.n_moe_layers} layers): "
          f"{cfg.experts_per_phase * cfg.n_moe_layers}")


if __name__ == "__main__":
    main()
