"""Latency, throughput and memory of one prediction (practical project, notebooks 07 / 07b).

One device per process, so the CPU peak memory (ru_maxrss) belongs to that device's run only.
  --what model : batch-1 latency of the image path (preprocess + image encoder + similarity + argmax), the one-off
                 class-list encoding with and without the DP vector, batch-128 throughput, peak memory
  --what ocr   : EasyOCR latency on the same images
CLIP and every DP variant share the image path; a DP vector only changes the class text features, computed once
per class list. Token counts: ViT-B/32 at 224 px = 7x7 patches + 1 class token = 50 visual tokens per image;
each class prompt = 77 text positions, encoded once per class list (no generation, no retries).

Usage (from the Defense-Prefix repo root):
  python latency.py --device cuda|cpu --what model|ocr --images DIR --classes classes.json --token dp_token.pt --out DIR
"""
import argparse
import glob
import json
import os
import resource
import sys
import time

import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.getcwd())


def stats(ts):
    ts = sorted(ts)
    q = lambda p: ts[min(len(ts) - 1, int(round(p * (len(ts) - 1))))]
    return {"p50_ms": round(q(0.5), 2), "p95_ms": round(q(0.95), 2), "mean_ms": round(sum(ts) / len(ts), 2), "n": len(ts)}


def timed(fn, sync, n):
    ts = []
    for _ in range(n):
        if sync: torch.cuda.synchronize()
        t0 = time.perf_counter(); fn()
        if sync: torch.cuda.synchronize()
        ts.append(1000 * (time.perf_counter() - t0))
    return stats(ts)


def run_model(device, images, classes, token_path, n_img):
    import clip
    from utils.non_nv import encode_text_with_learnt_tokens
    model, preprocess = clip.load("ViT-B/32", device=device)
    model.eval()
    model.encode_text_with_learnt_tokens = type(model.encode_text)(encode_text_with_learnt_tokens, model)
    tok = torch.load(token_path, map_location=device, weights_only=False).detach()
    tok = (tok.unsqueeze(0) if tok.dim() == 1 else tok).to(device).type(model.dtype)
    star = clip.tokenize(["*"]).to(device)[0][1]
    sync = device == "cuda"
    out = {"device": torch.cuda.get_device_name(0) if sync else f"cpu ({os.cpu_count()} threads)",
           "n_classes": len(classes), "visual_tokens_per_image": 50, "text_positions_per_class": 77,
           "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 1), "dp_vector_params": int(tok.numel())}
    with torch.no_grad():
        def text_plain():
            return F.normalize(model.encode_text(clip.tokenize([f"a photo of a {c}." for c in classes]).to(device)), dim=-1)
        def text_dp():
            t = clip.tokenize([f"a photo of a * {c}." for c in classes]).to(device)
            return F.normalize(model.encode_text_with_learnt_tokens(t, star, tok.unsqueeze(0), is_emb=False), dim=-1)
        text_plain(); text_dp()
        out["class_list_once_clip"] = timed(text_plain, sync, 5)
        out["class_list_once_dp"] = timed(text_dp, sync, 5)
        T_clip, T_dp = text_plain(), text_dp()
        if sync: torch.cuda.reset_peak_memory_stats()
        ims = [Image.open(p).convert("RGB") for p in images[:n_img]]
        it = iter(ims * 1000)
        def image_path(T):
            x = preprocess(next(it)).unsqueeze(0).to(device)
            return (F.normalize(model.encode_image(x), dim=-1) @ T.T).argmax(-1).item()
        for _ in range(5): image_path(T_clip)
        out["per_image_clip"] = timed(lambda: image_path(T_clip), sync, n_img)
        out["per_image_dp"] = timed(lambda: image_path(T_dp), sync, n_img)
        # throughput with a batch of 128 already-preprocessed images (encoder + similarity only)
        xb = torch.stack([preprocess(ims[i % len(ims)]) for i in range(128)]).to(device)
        (model.encode_image(xb[:8]) @ T_dp.T)
        r = timed(lambda: (F.normalize(model.encode_image(xb), dim=-1) @ T_dp.T).argmax(-1), sync, 3 if not sync else 10)
        out["batch128_images_per_s"] = round(128 / (r["p50_ms"] / 1000), 1)
        if sync:
            out["peak_gpu_mem_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    out["peak_cpu_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    return out


def run_ocr(device, images, n):
    import easyocr
    import numpy as np
    reader = easyocr.Reader(["en"], gpu=(device == "cuda"), verbose=False)
    ims = [np.asarray(Image.open(p).convert("RGB")) for p in images[:n]]
    reader.readtext(ims[0])
    it = iter(ims * 10)
    out = {"device": device, "ocr_per_image": timed(lambda: reader.readtext(next(it)), device == "cuda", n)}
    if device == "cuda":
        out["peak_gpu_mem_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    out["peak_cpu_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=["cuda", "cpu"], required=True)
    ap.add_argument("--what", choices=["model", "ocr"], required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--classes", default=None)
    ap.add_argument("--token", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.device == "cpu":
        torch.set_num_threads(os.cpu_count())
    images = sorted(glob.glob(os.path.join(args.images, "*")))
    if args.what == "model":
        res = run_model(args.device, images, json.load(open(args.classes)), args.token, args.n)
    else:
        res = run_ocr(args.device, images, min(args.n, 30 if args.device == "cpu" else 100))
    path = os.path.join(args.out, f"latency_{args.what}_{args.device}.json")
    json.dump(res, open(path, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
