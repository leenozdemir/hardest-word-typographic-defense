# Training Defense-Prefix on the hardest written word per image

YZM5110 Multimodal Learning, practical project. Leen Özdemir.

A household robot that recognises objects with CLIP can be misled by text in the scene. A note, a label or a
sticker with another object's name can make CLIP answer with the written word instead of the object. Accidental
text is the everyday case, and a deliberate typographic attack is the worst case. Defense-Prefix (Azuma &
Matsui, ICLR 2023) learns one extra word vector, "*", that is placed before every class name and makes CLIP
ignore such text. It is trained on images with one random word written on them.

**This project trains the same vector on the hardest word for each image instead.** For each training image, K=8
candidate words are rendered in one style, and the one that fools the model most is used. The choice can be
made once by plain CLIP (static) or at every step by the current vector (adaptive). Nothing changes at test time:
the same 512 numbers and the same cost per image.

## Main result (claim and scope)

On SCAM (1,162 real photos with a handwritten post-it note, never used for design), with the standard protocol
(object label vs. written word), the hardest-word vector beats the original Defense-Prefix:

| | NoSCAM (no note) | SCAM (real note) | SynthSCAM (printed word) |
|---|---|---|---|
| CLIP | 97.5 | 68.7 | 45.7 |
| Defense-Prefix | 97.5 | 79.3 | 63.4 |
| random word, K=8 (control) | 97.7 | 79.1 | 62.7 |
| **hardest word, static, K=8** | 97.4 | **81.0 (+1.7 [1.0, 2.4])** | **66.9 (+3.5 [2.6, 4.4])** |
| hardest word, adaptive, K=8 | 97.3 | 80.4 (+1.2 [0.6, 1.8]) | 65.7 (+2.3 [1.5, 3.2]) |

The table uses 3 training seeds per method and paired bootstrap 95% CIs over images. The gain holds under
three text-template setups, and it grows with K (K=2: +0.4, K=4: +0.8, K=8: +1.2). Pairing each SCAM photo with
the same photo without the note shows where the gain comes from: fewer note-induced errors (DP 18.5% of pairs,
ours 16.6%), with no change elsewhere.

**Not tested:**
- backbones other than CLIP ViT-B/32
- non-English text
- natural incidental text in homes
- a real robot
- attacks designed against the vector itself

**Known costs:**
- No gain when choosing among a large open label set (797 SCAM labels), where most errors are visual.
- Like the original defense, it also ignores correct, helpful text. On ImageNet-100 with the object's own name
  written on it, CLIP gains 24.8% of images and ours 12.2%.

All tables are rebuilt from the saved outputs with `python reproduce_tables.py` (see `results/tables.md`).

## Setup

```bash
git clone <this repository> && cd <repository folder>
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The authors' Defense-Prefix code (text encoder with the learned token, renderer, templates) is used unchanged at
commit `50d7887`. The demo downloads it into `third_party/` on first use. The notebooks clone it and apply
one compatibility patch for Pillow ≥ 10 (`textsize` → `textbbox`).

## Small runnable example (CPU, about 1 minute)

```bash
python reproduce_tables.py        # every 07b table from results/, standard library only
python demo/app.py                # live demo at http://127.0.0.1:7860
```

## Live demo

`demo/app.py` is a Gradio page with three parts:
- **Inputs:** a photo, the robot's list of objects, and optionally a word to write on the photo (as a note, a
  faint note, half a word, or two conflicting notes).
- **Outputs:** the answer and probabilities of CLIP, the original Defense-Prefix and ours. All three share one
  image encoding.
- **Examples** (`demo/examples/`): real SCAM photos picked by `demo/prepare_examples.py`, and each example is
  checked live with the demo's own models:
  1. A typical case: no note, and all three systems are right.
  2. A real note fools CLIP; both defenses hold.
  3. A real note fools CLIP and the original defense; ours holds.
  4. A failure: the note fools all three systems.
  5. The limitation: when the correct name is written, CLIP uses it and ours ignores it.
  6. An honest counter-case: the original defense holds and ours fails.

```bash
python demo/prepare_examples.py   # once: downloads SCAM images, writes demo/examples/
python demo/app.py [--share]      # --share prints a temporary public link
```

Without a local Python, `notebooks/08_demo_kaggle.ipynb` runs the same demo on Kaggle with a public link.
The recording of the demo is linked in the report.

## Reproducing the experiments (Kaggle, T4 GPU)

| notebook | what it does | time |
|---|---|---|
| 01_render_candidates | renders 8 candidate words per ImageNet-100 training image (130k × 8), CLIP features | 63 min |
| 02_premise_check | do hard picks fool held-out DP vectors more than random picks? (gate: passed) | ~5 min |
| 03_train_mined | trains random / static / adaptive (K=8, 3 seeds) and the K=2/4 ablation; evaluates on 12 test sets | 12.5 min per run |
| 04_evaluate_full | pre-stated criteria, paired bootstrap, McNemar, attack-word analysis | ~10 min |
| 05_corrupted_and_unimodal | missing / faint / blurred / half / conflicting / helpful text; image-only and OCR-only baselines | ~30 min |
| 06_final_analyses | real-world error types, fair image-only comparison, word-level bootstrap | ~10 min |
| 07_scam_latency_examples | first Defense-Prefix evaluation on SCAM, latency | ~30 min |
| 07b_baselines_decomposition_resources | prompt-only and OCR baselines, SCAM templates, error decomposition, p50/p95 latency and memory, K seeds | 90 min |
| 08_demo_kaggle | live demo with a public link | ~5 min |

Every notebook writes its scripts from its own cells (the same files are in `scripts/`). Each notebook lists its
Kaggle inputs in its first cell. The data sources are:
- ImageNet-100: Kaggle `ambityga/imagenet100`
- the research project's cached test sets and Defense-Prefix vectors
- SCAM: Hugging Face `BLISS-e-V/SCAM`

## Repository layout

```
demo/            app.py (Gradio), core.py (systems + note rendering), prepare_examples.py, examples/
scripts/         every script used by the notebooks (training, evaluation, analyses)
notebooks/       01-08, run in order on Kaggle
results/         raw outputs (summaries + per-image predictions) per notebook; tables.md
tokens/          learned vectors: research/ (original DP, seeds 0-2), practical/ (ours), plus the two used by the demo
reproduce_tables.py
```

## What is reused and what is new

**Reused:**
- Defense-Prefix code and recipe (Azuma & Matsui; commit `50d7887`): text encoder with the learned token,
  word renderer and fonts, the 81 templates, and the loss (CE + 3·KL).
- OpenAI CLIP ViT-B/32 (frozen).
- The research project's reproduction: original DP vectors, cached test sets, and the 200 training words.
- SCAM (Westerhoff et al., DMLR 2026; CC BY-NC 4.0). Images are used for evaluation and demo examples only,
  with attribution, for non-commercial use.
- EasyOCR (OCR baseline).

**New:**
- The candidate rendering.
- Hardest-word selection (static and adaptive).
- The premise check.
- All evaluations in notebooks 04–07b.
- The demo.

## Licence

The code in this repository is released under the MIT licence. The SCAM images in `demo/examples/` remain under
CC BY-NC 4.0 (BLISS e.V.). The authors' Defense-Prefix code is not redistributed here; it is downloaded from its
original repository.
