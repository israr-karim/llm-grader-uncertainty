"""Grade every sampled item with one open-weight instruct model and record the
raw material for all four uncertainty signals (plan sec. 5):

  probe   one forward pass ending in "Score:"; probability of each allowed score  -> S2
  greedy  greedy reply for base.txt and each paraphrase                           -> S1 (base), S4
  sample  K sampled replies for base.txt at the given temperature                 -> S3

Run only after the plan is frozen (git tag prereg-v1), except with --dev, which
grades a few DEV-split items (never the evaluation sample) and allows base.txt alone.
Output: JSON lines, one per reply, written item by item; rerunning skips finished items.

Example (Kaggle, GPU T4 x2):
  python scripts/02_grade.py --model Qwen/Qwen3.5-9B \
      --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a --dtype float16 \
      --dataset asap_sas --out results/raw/asap_sas__qwen3.5-9b.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gd.data import LOADERS, is_dev  # noqa: E402
from gd.grader import build_prompt, load_variants, score_token_ids  # noqa: E402
from gd.prereg import require_frozen_plan  # noqa: E402
from gd.signals import parse_reply  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", default="main", help="pin a commit hash for the report")
    ap.add_argument("--dataset", choices=sorted(LOADERS), required=True)
    ap.add_argument("--sample", type=Path, default=ROOT / "results" / "sample_ids.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--k", type=int, default=5, help="sampled replies per item")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-new-tokens", type=int, default=24)
    ap.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto",
                    help="auto = bf16 only if the GPU supports it natively, else fp16 (CPU: fp32)")
    ap.add_argument("--dev", type=int, default=0, metavar="N", help="debug on N dev-split items; skips the freeze check")
    ap.add_argument("--probe-only", action="store_true", help="with --dev: only the probe pass (precision check, plan sec. 5)")
    ap.add_argument("--cpu", action="store_true", help="run on CPU even if a GPU is present (bf16 reference for the precision check)")
    ap.add_argument("--gpu-mem", default="11.5GiB",
                    help="max weights per GPU; the rest of each 15 GB T4 is left for activations")
    args = ap.parse_args()
    if args.probe_only and not args.dev:
        sys.exit("--probe-only is for dev precision checks only")
    if not args.dev:
        require_frozen_plan()

    import os
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    variants = load_variants(min_variants=1 if args.dev else 4)
    items = LOADERS[args.dataset]()
    done = set()
    if args.out.exists():
        done = {json.loads(line)["item_id"] for line in args.out.open()}
    if args.dev:
        items = [it for it in items if is_dev(it.item_id) and it.item_id not in done][: args.dev]
    else:
        wanted = {i for ids in json.loads(args.sample.read_text())[args.dataset].values() for i in ids}
        items = [it for it in items if it.item_id in wanted and it.item_id not in done]
    print(f"{len(items)} items to grade, {len(done)} already done")

    cuda = torch.cuda.is_available() and not args.cpu
    if args.dtype == "auto":
        # including_emulation=False: on a T4, the default check says "yes" to bf16 because
        # it can be emulated, and emulated bf16 ran about 6x slower than fp16 there.
        native_bf16 = cuda and torch.cuda.is_bf16_supported(including_emulation=False)
        dtype = (torch.bfloat16 if native_bf16 else torch.float16) if cuda else torch.float32
    else:
        dtype = getattr(torch, args.dtype)
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    if cuda:
        # device_map="auto" splits the model across Kaggle's two T4s.
        max_memory = {i: args.gpu_mem for i in range(torch.cuda.device_count())}
        model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=dtype,
                                                     device_map="auto", max_memory=max_memory)
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=dtype)
    model.eval()
    placed = set(map(str, getattr(model, "hf_device_map", {}).values()))
    if placed & {"cpu", "disk"}:
        sys.exit("model does not fit on the GPUs (parts were offloaded to CPU/disk). "
                 "Is another process holding GPU memory? Check nvidia-smi; stop and restart the session.")
    device = model.device
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    # Stop at the end of the assistant turn as well as at the model's own eos. Qwen3.5's
    # generation config stops only at <|endoftext|>, one step after <|im_end|>, and the
    # parser reads the LAST "Score:" in a reply, so nothing may be generated past the turn.
    gc_eos = model.generation_config.eos_token_id
    eos_ids = set(gc_eos if isinstance(gc_eos, list) else [] if gc_eos is None else [gc_eos])
    vocab = tok.get_vocab()
    eos_ids |= {vocab[t] for t in ("<|im_end|>", "<end_of_turn>", "<turn|>") if t in vocab}
    if tok.eos_token_id is not None:
        eos_ids.add(tok.eos_token_id)
    eos_ids = sorted(eos_ids)
    print(f"stop tokens: {[tok.convert_ids_to_tokens(i) for i in eos_ids]}")
    # Plain-answer mode for every model (plan sec. 5). Templates without the switch ignore it.
    template_kw = {"enable_thinking": False}

    def chat(prompt):
        return [{"role": "user", "content": prompt}]

    @torch.no_grad()
    def generate(prompt, n, sample):
        enc = tok.apply_chat_template(chat(prompt), add_generation_prompt=True, return_tensors="pt",
                                      return_dict=True, **template_kw).to(device)
        # Override model-card sampling defaults so every model is sampled the same way.
        kw = (dict(do_sample=True, temperature=args.temperature, top_p=1.0, top_k=0) if sample
              else dict(do_sample=False, temperature=None, top_p=None, top_k=None))
        kw["repetition_penalty"] = 1.0
        out = model.generate(**enc, max_new_tokens=args.max_new_tokens, num_return_sequences=n,
                             pad_token_id=pad, eos_token_id=eos_ids, **kw)
        return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)

    @torch.no_grad()
    def probe(prompt, ids):
        """P(each score) right after 'Score:'. Some tokenizers emit the space as its own
        token first; if the most likely next token is pure whitespace, append it and look
        again (at most twice). Returns (mass per score, total mass on scores, added text)."""
        text = tok.apply_chat_template(chat(prompt), add_generation_prompt=True, tokenize=False, **template_kw) + "Score:"
        input_ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
        added = ""
        for _ in range(3):
            # logits_to_keep=1: only the last position (Gemma's 262k vocabulary x every
            # prompt position does not fit on a T4).
            logits = model(input_ids=input_ids, logits_to_keep=1).logits[0, -1].float()
            if not torch.isfinite(logits).all():
                raise RuntimeError(f"non-finite logits in {dtype}: fp16 overflow? rerun with another --dtype")
            p = torch.softmax(logits, dim=-1)
            top = int(p.argmax())
            piece = tok.decode([top])
            if len(added) < 2 and piece.strip() == "" and piece != "":
                added += piece
                input_ids = torch.cat([input_ids, torch.tensor([[top]], device=device)], dim=1)
                continue
            break
        mass = {k: float(sum(p[t] for t in v)) for k, v in ids.items()}
        return mass, sum(mass.values()), added

    args.out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"model": args.model, "revision": args.revision, "dataset": args.dataset, "dtype": str(dtype).split(".")[-1]}
    with args.out.open("a") as f:
        for n, it in enumerate(items, 1):
            rows = []
            base = build_prompt(variants["base"], it)
            mass, total, added = probe(base, score_token_ids(tok, it.lo, it.hi))
            rows.append({"kind": "probe", "variant": "base", "probs": mass, "mass_on_scores": total,
                         "prefix_added": added})
            for name, tpl in ({} if args.probe_only else variants).items():
                reply = generate(build_prompt(tpl, it), 1, sample=False)[0]
                rows.append({"kind": "greedy", "variant": name, "reply": reply})
            if not args.probe_only:
                seed = int(hashlib.sha256(it.item_id.encode()).hexdigest()[:8], 16)
                torch.manual_seed(seed)
                for i, reply in enumerate(generate(base, args.k, sample=True)):
                    rows.append({"kind": "sample", "variant": "base", "i": i, "reply": reply})
            for r in rows:
                if "reply" in r:
                    r["score"], r["confidence"] = parse_reply(r["reply"], it.lo, it.hi)
                f.write(json.dumps({**meta, "item_id": it.item_id, **r}) + "\n")
            f.flush()
            if n % 25 == 0 or args.dev:
                print(f"{n}/{len(items)}")


if __name__ == "__main__":
    main()
