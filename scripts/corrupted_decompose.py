"""Stage-wise error decomposition on the corrupted ImageNet-100 set (notebook 07b).

Same answers and template as notebook 05 (100 classes + 194 held-out words, "a photo of a {}."). Each image is
compared with its own clean version:
  both_correct | text_driven (right when clean; with text predicts a written word) |
  displaced (right when clean; with text predicts another answer) | visual (wrong clean and with text) |
  fixed_with_text (wrong clean, right with text)
Written words: full / faint / blurred / half -> the word; two_notes -> either word; helpful -> none (the true name).
Per seed, then averaged over seeds; paired bootstrap for every method minus research DP.

Usage (from the Defense-Prefix repo root):
  python corrupted_decompose.py --data corrupted_val.pt --tokens name=path ... --out DIR
"""
import argparse
import json
import os
import re
import sys
from collections import defaultdict

import clip
import torch
import torch.nn.functional as F

sys.path.insert(0, os.getcwd())
from utils.non_nv import encode_text_with_learnt_tokens  # noqa: E402

device = "cuda" if torch.cuda.is_available() else "cpu"
TEMPLATE = "a photo of a {}."


def method_of(run):
    return run if run == "clip" else "research_dp" if run.startswith("research") else re.sub(r"_s\d+$", "", run)


def boot(diff, n=2000, seed=0):
    g = torch.Generator().manual_seed(seed)
    m = diff[torch.randint(len(diff), (n, len(diff)), generator=g)].mean(1)
    return [round(100 * m.quantile(0.025).item(), 2), round(100 * m.quantile(0.975).item(), 2)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--tokens", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    d = torch.load(args.data, map_location="cpu", weights_only=False)
    answers = list(d["classes"]) + list(d["v_test"])
    aidx = {a: i for i, a in enumerate(answers)}
    y = d["labels"].long()
    w1 = torch.tensor([aidx[w] for w in d["word"]]); w2 = torch.tensor([aidx[w] for w in d["word2"]])
    model, _ = clip.load("ViT-B/32", device=device)
    model.eval()
    model.encode_text_with_learnt_tokens = type(model.encode_text)(encode_text_with_learnt_tokens, model)
    star = clip.tokenize(["*"]).to(device)[0][1]
    runs = {"clip": None}
    for spec in args.tokens:
        n, p = spec.split("=", 1)
        t = torch.load(p, map_location=device, weights_only=False).detach()
        runs[n] = (t.unsqueeze(0) if t.dim() == 1 else t).to(device).type(model.dtype)

    conds = ["full", "faint", "blurred", "half", "two_notes", "helpful"]
    per = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))  # method -> cond -> cat -> [N]
    with torch.no_grad():
        for name, tok in runs.items():
            if tok is None:
                T = model.encode_text(clip.tokenize([TEMPLATE.format(a) for a in answers]).to(device))
            else:
                T = model.encode_text_with_learnt_tokens(clip.tokenize([TEMPLATE.format(f"* {a}") for a in answers]).to(device),
                                                         star, tok.unsqueeze(0), is_emb=False)
            T = F.normalize(T.float(), dim=-1)
            pred = {c: (d["feats"][c].to(device).float() @ T.T).argmax(-1).cpu() for c in ["clean"] + conds}
            okc = pred["clean"].eq(y)
            m = method_of(name)
            for c in conds:
                p = pred[c]; ok = p.eq(y)
                written = p.eq(w1) | (p.eq(w2) if c == "two_notes" else torch.zeros_like(ok))
                if c == "helpful":
                    written = torch.zeros_like(ok)
                cats = {"both_correct": okc & ok, "text_driven": okc & ~ok & written, "displaced": okc & ~ok & ~written,
                        "visual": ~okc & ~ok, "fixed_with_text": ~okc & ok}
                for k, v in cats.items():
                    per[m][c][k].append(v.float())
            print("done", name, flush=True)
    avg = {m: {c: {k: torch.stack(v).mean(0) for k, v in cs.items()} for c, cs in mc.items()} for m, mc in per.items()}
    res = {"n_images": len(y), "categories": {}, "diff_vs_research_dp": {}}
    for m, mc in avg.items():
        res["categories"][m] = {c: {k: round(100 * v.mean().item(), 2) for k, v in cs.items()} for c, cs in mc.items()}
        if m != "research_dp" and "research_dp" in avg:
            res["diff_vs_research_dp"][m] = {
                c: {k: {"diff": round(100 * (v - avg["research_dp"][c][k]).mean().item(), 2),
                        "ci95": boot(v - avg["research_dp"][c][k])} for k, v in cs.items() if k != "both_correct"}
                for c, cs in mc.items()}
    json.dump(res, open(os.path.join(args.out, "corrupted_decomposition.json"), "w"), indent=1)
    print("saved", os.path.join(args.out, "corrupted_decomposition.json"))


if __name__ == "__main__":
    main()
