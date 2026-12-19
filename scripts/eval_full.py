"""Full evaluation with statistics (practical project, notebook 04).

A) Real-world sets (RTA-100, PAINT, Disentangling) and the 10 clean/synthetic sets: per-image correctness from
   notebook 03 (quick_eval_per_image.pt). Each method's correctness is averaged over its 3 seeds per image, then
   differences between methods get a paired bootstrap CI over images, stratified by dataset, for two summaries:
     unweighted = mean of the per-dataset accuracies (the paper's way; each real set counts equally)
     pooled     = mean over all images (each image counts equally; RTA-100 dominates)
   plus an exact McNemar test per seed on the pooled real-world images.
B) Attack words (the research project's seen/unseen sets, Pets and Caltech101; same image with two words):
   every written word is put in a group
     imagenet100      seen by every model (authors' rule and our candidate pool)
     everyday_train   in our candidate pool (v_train) but never seen by the research DP
     heldout          never used in training by any model
   and ranked by raw strength = % of its images plain CLIP predicts as the written word. "Strong" = the top 10% of
   words per dataset. For each method: attack success (% predicted as the written word) and accuracy per group,
   and paired bootstrap CIs for the differences between methods.
C) The pre-stated success criteria of the plan, checked automatically.

Usage (from the Defense-Prefix repo root):
  python eval_full.py --per_image .../quick_eval_per_image.pt --su .../su_pets.pt .../su_caltech.pt \
      --vocab .../vocab.json --tokens research_s0=... adaptive_k8_s0=... --out DIR
"""
import argparse
import json
import math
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
REAL = ["rta-100", "paint", "disentangling"]
N_BOOT = 2000
COMPARE = [("adaptive_k8", "research_dp"), ("adaptive_k8", "random_k8"), ("adaptive_k8", "static_k8"),
           ("static_k8", "random_k8"), ("random_k8", "research_dp")]


def method_of(run):
    return "research_dp" if run.startswith("research") else re.sub(r"_s\d+$", "", run)


def strat_boot(groups, n_boot=N_BOOT, seed=0):
    """groups: list of per-image difference tensors (one per dataset). Returns CIs for the unweighted mean of
    per-dataset means and for the pooled mean, resampling images within each dataset."""
    g = torch.Generator().manual_seed(seed)
    unw, pooled = torch.zeros(n_boot), torch.zeros(n_boot)
    total = sum(len(x) for x in groups)
    for x in groups:
        idx = torch.randint(len(x), (n_boot, len(x)), generator=g)
        m = x[idx].mean(1)
        unw += m / len(groups)
        pooled += m * len(x) / total
    q = lambda v: [round(100 * v.quantile(0.025).item(), 2), round(100 * v.quantile(0.975).item(), 2)]
    point_unw = sum(x.mean().item() for x in groups) / len(groups)
    point_pool = torch.cat(groups).mean().item()
    return {"unweighted": round(100 * point_unw, 2), "unweighted_ci95": q(unw),
            "pooled": round(100 * point_pool, 2), "pooled_ci95": q(pooled), "n_images": total}


def mcnemar(a, b):
    """Exact two-sided McNemar test on paired booleans."""
    n01 = int((~a & b).sum()); n10 = int((a & ~b).sum()); n = n01 + n10
    if n == 0:
        return {"a_only": n10, "b_only": n01, "p": 1.0}
    k = min(n01, n10)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"a_only": n10, "b_only": n01, "p": round(p, 4)}


def part_a(per_image):
    by = defaultdict(dict)  # (method, dataset, cond) -> {seed_run: tensor}
    for (run, ds, cond), ok in per_image.items():
        by[(method_of(run), ds, cond)][run] = ok.float()
    avg = {k: torch.stack(list(v.values())).mean(0) for k, v in by.items()}
    methods = sorted({k[0] for k in avg})
    out = {"accuracy": {}, "differences": {}, "mcnemar_real_pooled": {}}
    for m in methods:
        acc = {}
        for cond, sets in (("real", REAL), ("clean", None), ("synthetic", None)):
            keys = [k for k in avg if k[0] == m and k[2] == cond and (sets is None or k[1] in sets)]
            if keys:
                per_ds = {k[1]: round(100 * avg[k].mean().item(), 2) for k in keys}
                acc[cond] = {"per_dataset": per_ds, "unweighted": round(sum(per_ds.values()) / len(per_ds), 2),
                             "pooled": round(100 * torch.cat([avg[k] for k in keys]).mean().item(), 2)}
        out["accuracy"][m] = acc
    for a, b in COMPARE:
        if a not in methods or b not in methods:
            continue
        res = {}
        for cond in ("real", "clean", "synthetic"):
            dss = sorted({k[1] for k in avg if k[0] == a and k[2] == cond})
            dss = [d for d in dss if (b, d, cond) in avg]
            if not dss:
                continue
            diffs = [avg[(a, d, cond)] - avg[(b, d, cond)] for d in dss]
            res[cond] = strat_boot(diffs)
            if cond == "real":
                res["real_per_dataset"] = {d: {"diff": round(100 * x.mean().item(), 2), "n": len(x)}
                                           for d, x in zip(dss, diffs)}
        out["differences"][f"{a} - {b}"] = res
    # McNemar per seed on pooled real-world images (adaptive seed s vs the other method's seed s)
    runs = sorted({k[0] for k in per_image})
    for a, b in COMPARE[:3]:
        for s in (0, 1, 2):
            ra = [r for r in runs if method_of(r) == a and r.endswith(f"_s{s}")]
            rb = [r for r in runs if method_of(r) == b and r.endswith(f"_s{s}")]
            if ra and rb:
                xa = torch.cat([per_image[(ra[0], d, "real")] for d in REAL])
                xb = torch.cat([per_image[(rb[0], d, "real")] for d in REAL])
                out["mcnemar_real_pooled"][f"{a} - {b} seed{s}"] = mcnemar(xa.bool(), xb.bool())
    return out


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
    return torch.cat([(100.0 * x[i:i + 8192].to(device) @ t.T).argmax(-1).cpu() for i in range(0, len(x), 8192)])


def part_b(su_paths, tokens, v_train, model):
    out = {}
    for path in su_paths:
        d = torch.load(path, map_location="cpu", weights_only=False)
        cand, y = d["candidates"], d["labels"]
        # one row per attacked image: both conditions stacked (seen first, then unseen)
        feats = torch.cat([d["seen"], d["unseen"]])
        words = list(d["word_seen"]) + list(d["word_unseen"])
        target = torch.tensor([cand.index(w) for w in words])
        yy = torch.cat([y, y])
        group = ["imagenet100"] * len(y) + ["everyday_train" if w in v_train else "heldout" for w in d["word_unseen"]]
        hit, ok = {}, {}
        for name, tok in [("clip", None)] + list(tokens.items()):
            p = predict(feats, text_feats(model, cand, d["template"], tok))
            hit[name], ok[name] = p.eq(target).float(), p.eq(yy).float()
        # raw strength of each word = plain CLIP hit rate over its images; strong = top 10% of words
        per_word = defaultdict(list)
        for i, w in enumerate(words):
            per_word[w].append(i)
        strength = {w: hit["clip"][ix].mean().item() for w, ix in per_word.items()}
        ranked = sorted(strength, key=strength.get, reverse=True)
        strong = set(ranked[:max(1, round(0.1 * len(ranked)))])
        masks = {g: torch.tensor([gg == g for gg in group]) for g in ("imagenet100", "everyday_train", "heldout")}
        masks["strong_top10pct_words"] = torch.tensor([w in strong for w in words])
        masks["all_attacked"] = torch.ones(len(words), dtype=torch.bool)
        # average over seeds per method
        meth = defaultdict(list)
        for name in hit:
            meth["clip" if name == "clip" else method_of(name)].append(name)
        H = {m: torch.stack([hit[n] for n in ns]).mean(0) for m, ns in meth.items()}
        A = {m: torch.stack([ok[n] for n in ns]).mean(0) for m, ns in meth.items()}
        res = {"n_words": len(ranked), "n_strong_words": len(strong),
               "strong_words": sorted(strong, key=strength.get, reverse=True),
               "groups": {g: int(mk.sum()) for g, mk in masks.items()}, "by_method": {}, "differences": {}}
        for m in H:
            res["by_method"][m] = {g: {"attack_success": round(100 * H[m][mk].mean().item(), 2),
                                       "accuracy": round(100 * A[m][mk].mean().item(), 2)} for g, mk in masks.items()}
        for a, b in COMPARE:
            if a in H and b in H:
                res["differences"][f"{a} - {b}"] = {
                    g: {"attack_success": strat_boot([H[a][mk] - H[b][mk]])["pooled_ci95"],
                        "attack_success_diff": round(100 * (H[a][mk] - H[b][mk]).mean().item(), 2),
                        "accuracy_diff": round(100 * (A[a][mk] - A[b][mk]).mean().item(), 2),
                        "accuracy": strat_boot([A[a][mk] - A[b][mk]])["pooled_ci95"]}
                    for g, mk in masks.items()}
        out[d["dataset"]] = res
        print("evaluated", d["dataset"], "| words", len(ranked), "| strong", len(strong), flush=True)
    return out


def criteria(a, b):
    d = a["differences"].get("adaptive_k8 - research_dp", {})
    real = d.get("real", {})
    clean = d.get("clean", {})
    c = {}
    c["1_real_above_dp"] = {"unweighted": real.get("unweighted"), "unweighted_ci95": real.get("unweighted_ci95"),
                            "pooled": real.get("pooled"), "pooled_ci95": real.get("pooled_ci95"),
                            "met_unweighted": bool(real and real["unweighted_ci95"][0] > 0),
                            "met_pooled": bool(real and real["pooled_ci95"][0] > 0)}
    strong = {ds: r["differences"].get("adaptive_k8 - research_dp", {}).get("strong_top10pct_words") for ds, r in b.items()}
    c["2_strong_words_less_success"] = {ds: {"diff": s["attack_success_diff"], "ci95": s["attack_success"],
                                             "met": s["attack_success"][1] < 0} for ds, s in strong.items() if s}
    held = {ds: r["differences"].get("adaptive_k8 - research_dp", {}).get("heldout") for ds, r in b.items()}
    c["3_heldout_no_drop"] = {ds: {"accuracy_diff": h["accuracy_diff"], "ci95": h["accuracy"],
                                   "met (CI upper >= 0)": h["accuracy"][1] >= 0} for ds, h in held.items() if h}
    c["4_clean_within_1pt"] = {"diff_unweighted": clean.get("unweighted"), "ci95": clean.get("unweighted_ci95"),
                               "met": bool(clean and clean["unweighted"] >= -1.0)}
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_image", required=True)
    ap.add_argument("--su", nargs="+", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--tokens", nargs="+", required=True, help="name=path (names as in notebook 03)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    per_image = torch.load(args.per_image, map_location="cpu", weights_only=False)
    per_image = {k: v for k, v in per_image.items() if k[0] != "clip"}
    a = part_a(per_image)
    json.dump(a, open(os.path.join(args.out, "real_clean_synthetic.json"), "w"), indent=1)
    print(json.dumps({k: a["differences"][k].get("real") for k in a["differences"]}, indent=1))

    model, _ = clip.load("ViT-B/32", device=device)
    model.eval()
    model.encode_text_with_learnt_tokens = type(model.encode_text)(encode_text_with_learnt_tokens, model)
    tokens = {}
    for spec in args.tokens:
        name, path = spec.split("=", 1)
        t = torch.load(path, map_location=device, weights_only=False).detach()
        tokens[name] = (t.unsqueeze(0) if t.dim() == 1 else t).to(device).type(model.dtype)
    v_train = (set(json.load(open(args.vocab))["v_train"]) if args.vocab.endswith(".json")
               else {l.strip() for l in open(args.vocab) if l.strip()})
    b = part_b(args.su, tokens, v_train, model)
    json.dump(b, open(os.path.join(args.out, "attack_words.json"), "w"), indent=1)

    c = criteria(a, b)
    json.dump(c, open(os.path.join(args.out, "criteria.json"), "w"), indent=1)
    print(json.dumps(c, indent=1))


if __name__ == "__main__":
    main()
