# Can a written word make a home robot bring the wrong object?

**Training CLIP's typographic defense on the hardest word**

YZM5110 Multimodal Learning, practical project. Leen Özdemir.

A household robot that recognises objects with CLIP can be misled by text in the scene. A note, a label or a
sticker with another object's name can make CLIP answer with the written word instead of the object. Accidental
text is the everyday case, and a deliberate typographic attack is the worst case. Defense-Prefix (Azuma &
Matsui, ICCV 2023 Workshops) learns one extra word vector, "*", that is placed before every class name and makes CLIP
ignore such text. It is trained on images with one random word written on them.

**This project trains the same vector on the hardest word for each image instead.** For each training image, K=8
candidate words are rendered in one style, and the one that fools the model most is used. The choice can be
made once by plain CLIP (static) or at every step by the current vector (adaptive). Nothing changes at test time:
the same 512 numbers and the same cost per image.

## Links

| | |
|---|---|
| **Live demo** (Hugging Face Space) | https://huggingface.co/spaces/Leenozdemir/hardest-word-demo |
| **Report** | `Ozdemir_YZM5110_Practical.pdf` (submitted separately); LaTeX source in `report/` |
| **Research project** this builds on | https://github.com/leenozdemir/defense-prefix-reproduction (tag `v1.0-report`) |
| **Submitted version** of this repository | tag `v1.0-practical` |

**The home robots behind the use case** (the TidyBot and OK-Robot pages have videos of the robots in real homes):

| Work | What it shows | Link |
|---|---|---|
| TidyBot (Wu et al., Autonomous Robots 2023) | a robot that tidies a home and uses CLIP to recognise the object in front of it; videos of real-world trials | https://tidybot.cs.princeton.edu |
| OK-Robot (Liu et al., RSS 2024) | a robot that picks and drops objects named by a user, built on open models such as CLIP; videos from 10 real homes | https://ok-robot.github.io |
| Iranmanesh & Liu, 2026 | a sticker with the goal name misleads a simulated home robot (HomeRobot in Habitat) in 40 of 59 trials; paper only, no video | https://arxiv.org/abs/2605.18593 |

## Builds on the research project

This project continues the research project
[leenozdemir/defense-prefix-reproduction](https://github.com/leenozdemir/defense-prefix-reproduction)
(tag `v1.0-report`), a reproduction of Defense-Prefix. Continuing on the same topic was approved by the course
instructor. Taken from that tag, unchanged:

| item | here | origin in the research project |
|---|---|---|
| original Defense-Prefix vectors, seeds 0-2 | `prefix_vectors/research/dp_seed*/` | `runs/dp_seed*/` (retrained reproduction) |
| 12 cached test sets (CLIP features) | Kaggle dataset `dp-experiments-data` | `cache_test/` |
| training features of ImageNet-100 | Kaggle dataset `dp-train-imagenet100` | `train_imagenet100.pt` |
| 200 training words / 194 held-out words | `vocab.json`, used by notebooks 01 and 05 | `data/v_train.txt` and its held-out list |
| Pillow >= 10 patch of the authors' renderer | notebook cell 2 | the research project's Kaggle notebooks |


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

**Online:** https://huggingface.co/spaces/Leenozdemir/hardest-word-demo (free Hugging Face Space; it may need a
minute to wake up). A screen recording of the demo was sent to the instructor as a fallback.

`demo/app.py` is a Gradio page with five tabs: 1. the problem, 2. how CLIP decides, 3. what was changed,
4. **Try it**, 5. results.

**Try it** runs the same two-name test as the SCAM evaluation: the robot looks for one object while a written word
is visible, and each system chooses between the real object and the word.
- **Inputs:** a photo, the object's name, and the written word. The word can be drawn on the photo as a note, a
  faint note, half a word, or two conflicting notes, or be already on the photo (real SCAM notes).
- **Outputs:** for CLIP, the original Defense-Prefix and ours (static K=8, seed 0): the chosen name and whether
  it is the real object, fooled by the written word, or wrong.
- **Examples** (`demo/examples/`): 20 real SCAM photos chosen by `demo/prepare_examples.py` and checked with the
  demo's own models (saved predictions: `demo/examples/live_results.json`). They are picked to show every
  outcome, not the average:
  1. blank note (the word removed): all three right (3 photos);
  2. a real note fools CLIP and the original defense, ours is right (9);
  3. a real note fools CLIP, both defenses are right (4);
  4. the note fools all three, mostly large notes (3);
  5. ours fails while the original defense is right (1).
  Over all 1,162 SCAM photos: ours right and original wrong on 29, the reverse on 5, both wrong on 214.

```bash
python demo/prepare_examples.py   # once: downloads SCAM images, writes demo/examples/
python demo/app.py [--share]      # --share prints a temporary public link
python demo/make_figures.py       # figures with real SCAM photos -> figures/
```

Without a local Python, `notebooks/08_demo_kaggle.ipynb` runs the same demo on Kaggle with a public link.

## Report: LaTeX source, figures and tables

`report/` holds the LaTeX source of `Ozdemir_YZM5110_Practical.pdf` (IEEE-style two columns). Every figure and
the two appendix tables are made by code from the saved results, so they can be checked and rebuilt:

```bash
python scripts/make_report_figures.py   # -> report/figures/ (PDF for the report, PNG to look at); CPU, ~20 s
python scripts/make_report_tables.py    # -> report/tables/
cd report && latexmk -pdf main.tex      # -> report/main.pdf
```

`notebooks/09_results_analysis_plots.ipynb` runs the two scripts and shows every figure with its data source.

## Exact versions

`results/pip_freeze_kaggle.txt` lists the exact package versions of the Kaggle environment used for all runs
(Python 3.13, torch 2.11.0+cu130, Pillow 13; T4 GPU).

**Limits of reproducibility:** CLIP weights are downloaded from OpenAI's servers. SCAM is read from the Hugging
Face Hub; the runs used dataset snapshot `8c674f50dfa83e1d2a0a1c95653c39c347069d72`, and a later revision may
differ. The `--share` link of the demo depends on Gradio's tunnel service and lasts only while the demo runs.
GPU kernels are not bit-exact across hardware, but re-running notebook 04 on the same T4 setup gave identical
results.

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

ImageNet-100 is used for training and for the controlled corruption tests (faint, half, conflicting, helpful text),
following the original method, so the example images inside notebooks 05 and 07 show ImageNet classes (many
animals); the household use case is evaluated and illustrated with real photos from SCAM (`figures/`, the demo).

The raw outputs of every notebook are in `results/<notebook>/` (summaries, per-image predictions, figures);
large regenerable files (`train_candidates.pt`, `corrupted_val.pt`) are not included.

Every notebook writes its scripts from its own cells (the same files are in `scripts/`). Each notebook lists its
Kaggle inputs in its first cell. The data sources are:
- ImageNet-100: Kaggle `ambityga/imagenet100`
- the research project's cached test sets and Defense-Prefix vectors
- SCAM: Hugging Face `BLISS-e-V/SCAM`

## Repository layout

```
demo/            app.py (Gradio), core.py (systems + note rendering), prepare_examples.py, make_figures.py, examples/
figures/         report figures (SCAM household photos)
scripts/         every script used by the notebooks (training, evaluation, analyses)
notebooks/       01-08, run in order on Kaggle
results/         raw outputs (summaries + per-image predictions) per notebook; tables.md
prefix_vectors/  the learned prefix vectors (the defense itself): research/ (original DP, seeds 0-2), practical/ (ours)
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
