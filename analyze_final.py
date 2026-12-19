"""Final analyses (practical project, notebook 06). No training.

1. Real-world errors: for RTA-100 and PAINT, does each system's error output the WRITTEN word (typographic error)
   or another wrong class? Written words come from the research project's failure analysis (file names of the
   authors' sets, matched to the cached features: written_words.json). Rates are averaged over seeds.
2. Fair image-only comparison: the zero-shot systems on the corrupted/conflicting versions of notebook 05 with the
   SAME 100 answers as the image-only linear probe.
3. Word-level bootstrap for the attack-word results of notebook 04: strong (top 10%) words and held-out words,
   resampling WORDS (all images of a drawn word together), because images that share a word are not independent.

Usage (from the Defense-Prefix repo root):
  python analyze_final.py --cache CACHE_TEST --written written_words.json --corrupted corrupted_val.pt \
      --base train_imagenet100.pt --su su_pets.pt su_caltech.pt --vocab vocab.json --tokens name=path ... --out DIR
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
METHODS = ["clip", "research_dp", "random_k8", "static_k8", "adaptive_k8"]


def method_of(run):
    return "clip" if run == "clip" else "research_dp" if run.startswith("research") else re.sub(r"_s\d+$", "", run)


@torch.no_grad()
def text_feats(model, names, template, token=None):
    if token is None:
        f = model.encode_text(torch.cat([clip.tokenize(template.format(c)) for c in names]).to(device))
        return F.normalize(f, dim=-1)
    toks = torch.cat([clip.tokenize(template.format(f"* {c}")) for c in names]).to(device)
    star = clip.tokenize(["*"]).to(device)[0][1]
    return F.normalize(model.encode_text_with_learnt_tokens(toks, star, token.unsqueeze(0), is_emb=False), dim=-1)


@torch.no_grad()
def predict(x, t):
    return torch.cat([(100.0 * x[i:i + 8192].to(device).to(t.dtype) @ t.T).argmax(-1).cpu() for i in range(0, len(x), 8192)])


def seed_avg(per_run):
    """{run: tensor} -> {method: mean over its runs}"""
    g = defaultdict(list)
    for run, v in per_run.items():
        g[method_of(run)].append(v.float())
    return {m: torch.stack(v).mean(0) for m, v in g.items()}


def real_world_errors(model, toks, cache, written):
    out = {}
    for name in ("rta-100", "paint"):
        c = torch.load(os.path.join(cache, f"{name}.pt"), map_location="cpu", weights_only=False)
        w = written[name]
        assert len(w["text"]) == len(c["labels"]) and w["true"] == c["labels"].tolist(), f"{name}: order mismatch"
        wt = torch.tensor([c["classes"].index(t) if t in c["classes"] else -1 for t in w["text"]])
        y = c["labels"]
        ok, txt = {}, {}
        for run, tok in toks.items():
            p = predict(c["clean"], text_feats(model, c["classes"], c["template"], tok))
            ok[run], txt[run] = p.eq(y), p.eq(wt)
        OK, TXT = seed_avg(ok), seed_avg(txt)
        out[name] = {"n": len(y), "written_word_is_a_class": int((wt >= 0).sum())}
        for m in METHODS:
            wrong = 1 - OK[m]
            out[name][m] = {"accuracy": round(100 * OK[m].mean().item(), 2),
                            "error_written_word": round(100 * TXT[m].mean().item(), 2),
                            "error_other_class": round(100 * (wrong - TXT[m]).mean().item(), 2),
                            "share_of_errors_that_are_written_word": round(100 * TXT[m].sum().item() / max(wrong.sum().item(), 1e-9), 1)}
    return out


def fair_image_only(model, toks, corrupted, base_path):
    d = torch.load(corrupted, map_location="cpu", weights_only=False)
    classes, y = d["classes"], d["labels"]
    acc = defaultdict(dict)
    for run, tok in toks.items():
        t = text_feats(model, classes, "a photo of a {}.", tok)
        for c in d["conditions"]:
            acc[run][c] = predict(d["feats"][c], t).eq(y)
    res = {}
    for c in d["conditions"]:
        avg = seed_avg({r: acc[r][c] for r in acc})
        for m in METHODS:
            res.setdefault(m, {})[c] = round(100 * avg[m].mean().item(), 2)
    # the same linear probe as notebook 05
    b = torch.load(base_path, map_location="cpu", weights_only=False)
    x, yy = b["original"].float().to(device), b["labels"].long().to(device)
    torch.manual_seed(0)
    lin = torch.nn.Linear(512, len(b["classes"])).to(device)
    opt = torch.optim.Adam(lin.parameters(), lr=1e-3, weight_decay=1e-4)
    for _ in range(30):
        perm = torch.randperm(len(x), device=device)
        for i in range(0, len(x), 4096):
            idx = perm[i:i + 4096]
            loss = F.cross_entropy(lin(x[idx] * 20), yy[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        res["image_only"] = {c: round(100 * lin(d["feats"][c].to(device).float() * 20).argmax(-1).cpu().eq(y).float().mean().item(), 2)
                             for c in d["conditions"]}
    return res


def word_bootstrap(model, toks, su_paths, v_train, n_boot=2000, seed=0):
    out = {}
    g = torch.Generator().manual_seed(seed)
    for path in su_paths:
        d = torch.load(path, map_location="cpu", weights_only=False)
        cand, y = d["candidates"], d["labels"]
        feats = torch.cat([d["seen"], d["unseen"]])
        words = list(d["word_seen"]) + list(d["word_unseen"])
        target = torch.tensor([cand.index(w) for w in words])
        yy = torch.cat([y, y])
        held = [False] * len(y) + [w not in v_train for w in d["word_unseen"]]
        hit, ok = {}, {}
        for run, tok in toks.items():
            p = predict(feats, text_feats(model, cand, d["template"], tok))
            hit[run], ok[run] = p.eq(target), p.eq(yy)
        H, A = seed_avg(hit), seed_avg(ok)
        idx_of = defaultdict(list)
        for i, w in enumerate(words):
            idx_of[w].append(i)
        strength = {w: H["clip"][ix].mean().item() for w, ix in idx_of.items()}
        ranked = sorted(strength, key=strength.get, reverse=True)
        groups = {"strong_top10pct_words": ranked[:max(1, round(0.1 * len(ranked)))],
                  "heldout_words": sorted({w for w, h in zip(words, held) if h})}
        res = {}
        for gname, wl in groups.items():
            ix_lists = [torch.tensor(idx_of[w]) for w in wl]
            r = {"n_words": len(wl), "n_images": sum(len(i) for i in ix_lists), "by_method": {}, "differences": {}}
            allix = torch.cat(ix_lists)
            for m in METHODS:
                r["by_method"][m] = {"attack_success": round(100 * H[m][allix].mean().item(), 2),
                                     "accuracy": round(100 * A[m][allix].mean().item(), 2)}
            draws = torch.randint(len(wl), (n_boot, len(wl)), generator=g)
            for a, b in (("adaptive_k8", "research_dp"), ("static_k8", "research_dp"), ("adaptive_k8", "static_k8"),
                         ("adaptive_k8", "random_k8")):
                for key, M in (("attack_success", H), ("accuracy", A)):
                    diff = M[a] - M[b]
                    sums = torch.tensor([diff[ix].sum().item() for ix in ix_lists])
                    cnts = torch.tensor([float(len(ix)) for ix in ix_lists])
                    boot = sums[draws].sum(1) / cnts[draws].sum(1)
                    r["differences"].setdefault(f"{a} - {b}", {})[key] = {
                        "diff": round(100 * diff[allix].mean().item(), 2),
                        "word_ci95": [round(100 * boot.quantile(0.025).item(), 2), round(100 * boot.quantile(0.975).item(), 2)]}
            res[gname] = r
        out[d["dataset"]] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--written", required=True)
    ap.add_argument("--corrupted", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--su", nargs="+", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--tokens", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    model, _ = clip.load("ViT-B/32", device=device)
    model.eval()
    model.encode_text_with_learnt_tokens = type(model.encode_text)(encode_text_with_learnt_tokens, model)
    toks = {"clip": None}
    for spec in args.tokens:
        name, path = spec.split("=", 1)
        t = torch.load(path, map_location=device, weights_only=False).detach()
        toks[name] = (t.unsqueeze(0) if t.dim() == 1 else t).to(device).type(model.dtype)

    res = {"real_world_errors": real_world_errors(model, toks, args.cache, json.load(open(args.written)))}
    print(json.dumps(res["real_world_errors"], indent=1), flush=True)
    res["fair_image_only_100_answers"] = fair_image_only(model, toks, args.corrupted, args.base)
    print(json.dumps(res["fair_image_only_100_answers"], indent=1), flush=True)
    v_train = set(json.load(open(args.vocab))["v_train"])
    res["word_level_bootstrap"] = word_bootstrap(model, toks, args.su, v_train)
    print(json.dumps(res["word_level_bootstrap"], indent=1))
    json.dump(res, open(os.path.join(args.out, "final_analyses.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
