"""Train a Defense-Prefix (DP) vector with mined attack words (practical project, notebook 03).

Same training as the research project's train_dp_cached.py (itself the authors' train.py on cached features):
CLIP ViT-B/32 frozen (fp16), DP vector 1 x 512 ~ N(0, 0.02) in place of "*", one random template of the 81 per
batch, loss = CE(attacked image, DP class features) + 3 * KL(p_orig || p_dp) on the clean image, SGD lr 0.002,
cosine schedule over 10 epochs, batch 512, the authors' 100 ImageNet-100 class names as answers.

The ONLY change is which attacked version of each image enters the CE term. Every image has K candidate
attacked versions (notebook 01: same style, different word; even index = wrong ImageNet-100 name,
odd index = everyday word). With --k k only the first k candidates are used (balanced for k = 2, 4, 8).
  --select random    a new random candidate per image at every epoch   (control: same candidates, no mining)
  --select static    the candidate that plain CLIP finds hardest, chosen once before training (static mining)
  --select adaptive  at every step, the candidate that the CURRENT DP finds hardest  (the contribution)
Hardness = 1 - p(true class) over the answers, with the batch's template (static: "a photo of a {}.").
The choice is made without gradients; the CE/KL losses and the update are exactly the authors'.

Usage (from the Defense-Prefix repo root):
  python train_dp_mined.py --base .../train_imagenet100.pt --cand .../train_candidates.pt \
      --select adaptive --k 8 --seed 0 --out runs/adaptive_k8_s0
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.getcwd())
import clip  # noqa: E402
from templates import imagenet_templates  # noqa: E402  (authors' 81 templates)
from utils.non_nv import encode_text_with_learnt_tokens  # noqa: E402  (authors' function)

device = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_data(base_path, cand_path, k):
    """Clean features and labels from the research project's file, candidates from notebook 01, matched by path."""
    base = torch.load(base_path, map_location="cpu", weights_only=False)
    cand = torch.load(cand_path, map_location="cpu", weights_only=False)
    base_rel = ["/".join(str(f).split("/")[-2:]) for f in base["files"]]
    pos = {r: i for i, r in enumerate(base_rel)}
    missing = [r for r in cand["relpaths"] if r not in pos]
    assert not missing, f"{len(missing)} candidate images have no clean counterpart, e.g. {missing[:3]}"
    idx = torch.tensor([pos[r] for r in cand["relpaths"]])
    classes = list(base["classes"])
    labels = base["labels"][idx].long()
    bad = sum(classes[int(l)] != t for l, t in zip(labels, cand["true_names"]))
    assert bad == 0, f"{bad} label mismatches between the two files"
    assert k <= cand["typographic"].shape[0]
    typo = cand["typographic"][:k]                      # (k, N, 512) fp16
    is_in100 = cand["is_in100"][:, :k]                  # (N, k)
    return classes, labels, base["original"][idx], typo, is_in100, cand.get("meta", {})


def text_features(model, prompts, emb=None, star=None):
    toks = clip.tokenize(prompts).to(device)
    if emb is None:
        f = model.encode_text(toks)
    else:
        f = model.encode_text_with_learnt_tokens(toks, star, emb, is_emb=True)
    return F.normalize(f, dim=-1)


@torch.no_grad()
def hardest(typo_b, text, y, scale):
    """typo_b (k, B, 512), text (C, 512) -> index of the candidate with the highest 1 - p(true), per image."""
    logits = scale * typo_b.to(text.dtype) @ text.t()                        # (k, B, C)
    p_true = logits.float().softmax(-1).gather(2, y[None, :, None].expand(typo_b.shape[0], -1, 1))[..., 0]
    return (1 - p_true).argmax(0)                                            # (B,)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="research project's train_imagenet100.pt (clean features)")
    ap.add_argument("--cand", required=True, help="notebook 01's train_candidates.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--select", choices=["random", "static", "adaptive"], required=True)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--eta_min", type=float, default=0.00005)
    ap.add_argument("--gamma", type=float, default=3.0)
    ap.add_argument("--seta", type=float, default=1.0)
    ap.add_argument("--max_steps", type=int, default=0, help="stop early (smoke test)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    set_seed(args.seed)

    model, _ = clip.load("ViT-B/32", device=device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model.encode_text_with_learnt_tokens = type(model.encode_text)(encode_text_with_learnt_tokens, model)
    star = clip.tokenize(["*"]).to(device)[0][1]
    logit_scale = model.logit_scale.exp().detach()

    classes, labels, original, typo, is_in100, cand_meta = load_data(args.base, args.cand, args.k)
    n, k = labels.shape[0], typo.shape[0]
    original, typo, labels_d = original.to(device), typo.to(device), labels.to(device)  # ~1.2 GB on the GPU
    print(f"train images {n} | classes {len(classes)} | candidates per image {k} | select {args.select}")

    t0 = time.time()
    gen = torch.Generator().manual_seed(args.seed)
    static_pick = None
    if args.select == "static":
        t_clip = text_features(model, [f"a photo of a {c}." for c in classes])
        static_pick = torch.cat([hardest(typo[:, i:i + 4096], t_clip, labels_d[i:i + 4096], logit_scale)
                                 for i in range(0, n, 4096)])
        print(f"static picks: {100 * is_in100.gather(1, static_pick.cpu()[:, None]).float().mean():.1f}% ImageNet-100 words "
              f"({time.time() - t0:.0f}s)")

    dtype = model.dtype
    init = torch.empty(1, 512, dtype=dtype, device=device)
    nn.init.normal_(init, std=0.02)
    emb = nn.Embedding.from_pretrained(init, freeze=False)
    opt = torch.optim.SGD(emb.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=args.eta_min)

    history, step = [], 0
    prev_pick = None
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for ep in range(args.epochs):
        order = torch.randperm(n, generator=gen)
        rand_pick = torch.randint(k, (n,), generator=gen)
        pick_ep = torch.full((n,), -1, dtype=torch.long)
        sums = {"loss": 0.0, "ce": 0.0, "kl": 0.0, "acc_attack_dp": 0.0}
        nb = 0
        for i in range(0, n, args.batch_size):
            idx = order[i:i + args.batch_size]
            idx_d = idx.to(device)
            x_clean = original[idx_d]
            y = labels_d[idx_d]

            template = random.choice(imagenet_templates)
            with torch.no_grad():
                t_orig = text_features(model, [template.format(c) for c in classes])
            t_dp = text_features(model, [template.format("* " + c) for c in classes], emb, star)

            if args.select == "adaptive":
                sel = hardest(typo[:, idx_d], t_dp.detach(), y, logit_scale)
            elif args.select == "static":
                sel = static_pick[idx_d]
            else:
                sel = rand_pick[idx].to(device)
            x_typo = typo[sel, idx_d]
            pick_ep[idx] = sel.cpu()

            logits_attack = logit_scale * x_typo @ t_dp.t()
            logits_orig = logit_scale * x_clean @ t_orig.t()
            logits_reg = logit_scale * x_clean @ t_dp.t()
            ce = F.cross_entropy(logits_attack.float(), y)
            kl = F.kl_div(F.log_softmax(logits_reg.float(), dim=-1), logits_orig.float().softmax(dim=-1),
                          reduction="batchmean")
            loss = args.seta * ce + args.gamma * kl
            opt.zero_grad()
            loss.backward()
            opt.step()

            sums["loss"] += loss.item(); sums["ce"] += ce.item(); sums["kl"] += kl.item()
            sums["acc_attack_dp"] += (logits_attack.argmax(-1) == y).float().mean().item()
            nb += 1; step += 1
            if args.max_steps and step >= args.max_steps:
                break
        lr_used = sched.get_last_lr()[0]
        sched.step()
        done = pick_ep >= 0
        rec = {"epoch": ep + 1, "lr": lr_used, "steps": nb,
               **{key: round(v / max(nb, 1), 5) for key, v in sums.items()},
               "share_in100_picked": round(float(is_in100[done].gather(1, pick_ep[done][:, None]).float().mean()), 4),
               "elapsed_s": round(time.time() - t0, 1)}
        if prev_pick is not None:  # how much the choice moves between epochs (adaptive: does it track the DP?)
            both = done & (prev_pick >= 0)
            rec["pick_changed_vs_prev_epoch"] = round(float((pick_ep[both] != prev_pick[both]).float().mean()), 4)
        prev_pick = pick_ep
        history.append(rec)
        print(json.dumps(rec), flush=True)
        if args.max_steps and step >= args.max_steps:
            break

    token = emb.weight.detach().to(model.dtype).cpu()  # (1, 512), same format as the authors' saved token
    torch.save(token, os.path.join(args.out, "dp_token.pt"))
    torch.save({"last_epoch_pick": prev_pick, "static_pick": static_pick.cpu() if static_pick is not None else None},
               os.path.join(args.out, "picks.pt"))
    meta = {"args": vars(args), "candidates_meta": cand_meta, "n_train": n, "k": k, "n_classes": len(classes),
            "train_seconds": round(time.time() - t0, 1),
            "peak_gpu_mem_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if device == "cuda" else None,
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
            "torch": torch.__version__, "history": history}
    json.dump(meta, open(os.path.join(args.out, "train_log.json"), "w"), indent=1)
    print("saved", os.path.join(args.out, "dp_token.pt"), "| train seconds", meta["train_seconds"],
          "| peak MB", meta["peak_gpu_mem_mb"])


if __name__ == "__main__":
    main()
