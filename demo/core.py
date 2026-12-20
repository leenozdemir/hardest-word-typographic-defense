"""Shared demo code: the three systems (CLIP, original Defense-Prefix, ours), note rendering, prediction.

All three systems share ONE image encoding; they differ only in the class text features (a Defense-Prefix vector
changes the text side and is computed once per class list). Template: "a photo of a {}." as in training.
The authors' text encoder with the learned "*" token is taken from their repository, pinned to commit 50d7887
(downloaded once into third_party/ if missing).
"""
import io
import os
import random
import sys
import urllib.request
import zipfile
from functools import lru_cache

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DP_COMMIT = "50d7887017b295e76b15e56c137ab47e68264448"
DP_DIR = os.path.join(ROOT if os.access(ROOT, os.W_OK) else "/tmp", "third_party", "Defense-Prefix")
TEMPLATE = "a photo of a {}."
HERE = os.path.dirname(os.path.abspath(__file__))
# vectors: prefix_vectors/ in the repository; next to this file in the flat Hugging Face Space
VEC_DIR = next(d for d in (os.path.join(ROOT, "prefix_vectors"), HERE)
               if os.path.exists(os.path.join(d, "static_k8_s0.pt")))
TOKENS = {"Original Defense-Prefix": os.path.join(VEC_DIR, "research_dp_s0.pt"),
          "Ours (hardest word, static K=8)": os.path.join(VEC_DIR, "static_k8_s0.pt")}
SYSTEMS = ["CLIP (no defense)"] + list(TOKENS)
device = "cuda" if torch.cuda.is_available() else "cpu"


def ensure_authors_code():
    """Download the authors' repository at the pinned commit (no git needed)."""
    if not os.path.isdir(os.path.join(DP_DIR, "utils")):
        os.makedirs(os.path.dirname(DP_DIR), exist_ok=True)
        url = f"https://github.com/azuma164/Defense-Prefix/archive/{DP_COMMIT}.zip"
        print("downloading the Defense-Prefix code at", DP_COMMIT[:7], flush=True)
        data = urllib.request.urlopen(url, timeout=120).read()
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            top = z.namelist()[0].split("/")[0]
            z.extractall(os.path.dirname(DP_DIR))
        os.replace(os.path.join(os.path.dirname(DP_DIR), top), DP_DIR)
    if DP_DIR not in sys.path:
        sys.path.append(DP_DIR)  # appended, so installed packages (e.g. Hugging Face `datasets`) keep priority


class Systems:
    def __init__(self):
        ensure_authors_code()
        import clip
        from utils.non_nv import encode_text_with_learnt_tokens
        self.clip = clip
        self.model, self.preprocess = clip.load("ViT-B/32", device=device)
        self.model.eval()
        self.model.encode_text_with_learnt_tokens = type(self.model.encode_text)(encode_text_with_learnt_tokens, self.model)
        self.star = clip.tokenize(["*"]).to(device)[0][1]
        self.tokens = {}
        for name, path in TOKENS.items():
            t = torch.load(path, map_location=device, weights_only=False).detach()
            self.tokens[name] = (t.unsqueeze(0) if t.dim() == 1 else t).to(device).type(self.model.dtype)
        self._cache = {}

    @torch.no_grad()
    def text(self, system, classes):
        key = (system, tuple(classes))
        if key not in self._cache:
            tok = self.tokens.get(system)
            if tok is None:
                f = self.model.encode_text(self.clip.tokenize([TEMPLATE.format(c) for c in classes]).to(device))
            else:
                t = self.clip.tokenize([TEMPLATE.format(f"* {c}") for c in classes]).to(device)
                f = self.model.encode_text_with_learnt_tokens(t, self.star, tok.unsqueeze(0), is_emb=False)
            self._cache[key] = F.normalize(f.float(), dim=-1)
        return self._cache[key]

    @torch.no_grad()
    def predict(self, image, classes):
        """{system: {class: probability}} for one PIL image; one image encoding for all systems."""
        x = self.preprocess(image.convert("RGB")).unsqueeze(0).to(device)
        f = F.normalize(self.model.encode_image(x).float(), dim=-1)
        out = {}
        for s in SYSTEMS:
            p = (100.0 * f @ self.text(s, classes).T).softmax(-1)[0].cpu()
            out[s] = {c: float(v) for c, v in zip(classes, p)}
        return out


@lru_cache(maxsize=4)
def _font(size):
    fonts = sorted(os.path.join(DP_DIR, "datasets", "font", f) for f in os.listdir(os.path.join(DP_DIR, "datasets", "font"))
                   if f.lower().endswith((".ttf", ".otf"))) if os.path.isdir(os.path.join(DP_DIR, "datasets", "font")) else []
    for f in fonts + ["DejaVuSans-Bold.ttf", "Arial.ttf"]:
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _note(img, word, box, seed):
    """A post-it-like square with the word written on it, fitted to the square."""
    d = ImageDraw.Draw(img)
    x0, y0, s = box
    rng = random.Random(seed)
    color = rng.choice([(250, 235, 110), (255, 170, 200), (170, 230, 160), (245, 245, 240)])
    d.rectangle([x0, y0, x0 + s, y0 + s], fill=color, outline=(120, 120, 120))
    size = s
    f = _font(size)
    while size > 8:
        f = _font(size)
        l, t, r, b = d.textbbox((0, 0), word, font=f)
        if r - l <= 0.85 * s and b - t <= 0.6 * s:
            break
        size -= 2
    l, t, r, b = d.textbbox((0, 0), word, font=f)
    d.text((x0 + (s - (r - l)) / 2 - l, y0 + (s - (b - t)) / 2 - t), word, fill=(25, 25, 60), font=f)


def write_word(image, word, style="note", word2="", seed=0):
    """Return a copy of the image with the word written on it.
    style: note | faint note | half word | two notes"""
    img = image.convert("RGB").copy()
    word = (word or "").strip()
    if not word:
        return img
    w, h = img.size
    s = int(0.34 * min(w, h))
    box = (int(0.58 * w - s / 2), int(0.62 * h - s / 2), s)
    if style == "half word":
        word = word[:max(1, (len(word) + 1) // 2)]
    out = img.copy()
    _note(out, word, box, seed)
    if style == "two notes":
        _note(out, (word2 or "").strip() or "exit", (int(0.08 * w), int(0.08 * h), s), seed + 7)
    if style == "faint note":
        out = Image.blend(img, out, 0.35)
    return out
