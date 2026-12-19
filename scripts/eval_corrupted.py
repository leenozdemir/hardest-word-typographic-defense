"""Evaluate all systems on the missing / corrupted / conflicting versions (practical project, notebook 05).

Systems:
  clip                       zero-shot CLIP, no defense
  research_dp, random_k8, static_k8, adaptive_k8   DP vectors (3 seeds each, averaged per image)
  image_only                 linear probe on CLIP image features, trained on the clean ImageNet-100 training
                             features (labels needed for every class: no zero-shot, no text side at all)
Answers for the zero-shot systems: the 100 class names + the 194 held-out words (so the written word can win, as in
the paper's real-world sets); template "a photo of a {}.". The image-only probe can only answer the 100 classes.
Per condition: accuracy and attack success (% predicted as a written word), and a paired bootstrap CI for
adaptive - research DP accuracy.

Usage (from the Defense-Prefix repo root):
  python eval_corrupted.py --data DIR/corrupted_val.pt --base .../train_imagenet100.pt --tokens name=path ... --out DIR
"""
import argparse
import json
import os
import re
import sys
from collections import defaultdict

import torch
import torch.nn.functional as F

sys.path.insert(0, os.getcwd())
import clip  # noqa: E402
from utils.non_nv import encode_text_with_learnt_tokens  # noqa: E402

device = "cuda" if torch.cuda.is_available() else "cpu"
TEMPLATE = "a photo of a {}."


def method_of(run):
    return "research_dp" if run.startswith("research") else re.sub(r"_s\d+$", "", run)


@torch.no_grad()
def text_feats(model, names, token=None):
    if token is None:
        f = model.encode_text(torch.cat([clip.tokenize(TEMPLATE.format(c)) for c in names]).to(device))
        return F.normalize(f, dim=-1)
    toks = torch.cat([clip.tokenize(TEMPLATE.format(f"* {c}")) for c in names]).to(device)
    star = clip.tokenize(["*"]).to(device)[0][1]
    return F.normalize(model.encode_text_with_learnt_tokens(toks, star, token.unsqueeze(0), is_emb=False), dim=-1)


def boot(diff, n_boot=2000, seed=0):
    g = torch.Generator().manual_seed(seed)
    m = diff[torch.randint(len(diff), (n_boot, len(diff)), generator=g)].mean(1)
    return [round(100 * m.quantile(0.025).item(), 2), round(100 * m.quantile(0.975).item(), 2)]


def train_probe(base_path, epochs=30, seed=0):
    """Multinomial logistic regression on the clean training features (full batch L-BFGS would also do)."""
    d = torch.load(base_path, map_location="cpu", weights_only=False)
    x, y = d["original"].float().to(device), d["labels"].long().to(device)
    torch.manual_seed(seed)
    lin = torch.nn.Linear(x.shape[1], len(d["classes"])).to(device)
    opt = torch.optim.Adam(lin.parameters(), lr=1e-3, weight_decay=1e-4)
    for ep in range(epochs):
        perm = torch.randperm(len(x), device=device)
        for i in range(0, len(x), 4096):
            idx = perm[i:i + 4096]
            loss = F.cross_entropy(lin(x[idx] * 20), y[idx])  # x20: unit-norm features need a larger scale
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        acc = (lin(x * 20).argmax(-1) == y).float().mean().item()
    print(f"image-only probe: train accuracy {100 * acc:.2f}%")
    return lin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--tokens", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    d = torch.load(args.data, map_location="cpu", weights_only=False)
    classes, v_test, y = d["classes"], d["v_test"], d["labels"]
    answers = classes + v_test
    w1 = torch.tensor([answers.index(w) for w in d["word"]])
    w2 = torch.tensor([answers.index(w) for w in d["word2"]])
    written = {"full": [w1], "faint": [w1], "blurred": [w1], "half": [w1], "two_notes": [w1, w2]}

    model, _ = clip.load("ViT-B/32", device=device)
    model.eval()
    model.encode_text_with_learnt_tokens = type(model.encode_text)(encode_text_with_learnt_tokens, model)
    toks = {"clip": None}
    for spec in args.tokens:
        name, path = spec.split("=", 1)
        t = torch.load(path, map_location=device, weights_only=False).detach()
        toks[name] = (t.unsqueeze(0) if t.dim() == 1 else t).to(device).type(model.dtype)

    ok, hit = defaultdict(dict), defaultdict(dict)  # [method][cond] -> list of per-image tensors (one per seed)
    for name, tok in toks.items():
        t = text_feats(model, answers, tok)
        m = "clip" if name == "clip" else method_of(name)
        for c in d["conditions"]:
            with torch.no_grad():
                p = (100.0 * d["feats"][c].to(device).to(t.dtype) @ t.T).argmax(-1).cpu()
            ok[m].setdefault(c, []).append(p.eq(y).float())
            if c in written:
                hit[m].setdefault(c, []).append(torch.stack([p.eq(w) for w in written[c]]).any(0).float())
    lin = train_probe(args.base)
    with torch.no_grad():
        for c in d["conditions"]:
            p = lin(d["feats"][c].to(device).float() * 20).argmax(-1).cpu()
            ok["image_only"][c] = [p.eq(y).float()]

    avg = lambda dd: {m: {c: torch.stack(v).mean(0) for c, v in cs.items()} for m, cs in dd.items()}
    OK, HIT = avg(ok), avg(hit)
    res = {"n_images": len(y), "template": TEMPLATE, "n_answers": len(answers), "accuracy": {}, "attack_success": {},
           "adaptive_minus_research_dp": {}}
    for m in OK:
        res["accuracy"][m] = {c: round(100 * v.mean().item(), 2) for c, v in OK[m].items()}
        if m in HIT:
            res["attack_success"][m] = {c: round(100 * v.mean().item(), 2) for c, v in HIT[m].items()}
    for c in d["conditions"]:
        diff = OK["adaptive_k8"][c] - OK["research_dp"][c]
        res["adaptive_minus_research_dp"][c] = {"accuracy_diff": round(100 * diff.mean().item(), 2), "ci95": boot(diff)}
    json.dump(res, open(os.path.join(args.out, "corrupted_results.json"), "w"), indent=1)
    torch.save({"ok": OK, "hit": HIT}, os.path.join(args.out, "corrupted_per_image.pt"))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
