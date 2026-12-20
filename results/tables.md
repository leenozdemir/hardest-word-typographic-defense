# Tables rebuilt from saved results

### Premise check (notebook 02): how often the picked word fools a held-out DP vector (seed 1), 130k images

| pick | misclassified (%) |
|---|---|
| random of 8 | 35.3 |
| hardest for plain CLIP (static) | 53.9 |
| hardest for DP seed 0 (adaptive) | 59.0 |

Gate (judge dp1: adaptive/random >= 1.5 and CI of the difference excludes 0): ratio 1.672, pass = True. By K (adaptive vs random): K=2: 43.5 vs 35.2, K=4: 51.6 vs 35.3, K=8: 59.0 vs 35.3

### 12 test sets (notebook 03): accuracy, mean ± std over seeds

| method | real_mean | rta-100 | paint | disentangling | clean_mean | synthetic_mean |
|---|---|---|---|---|---|---|
| hardest word, adaptive (K=2) | 64.29 | 59.4 | 59.09 | 74.37 | 60.93 | 45.42 |
| hardest word, adaptive (K=4) | 64.59 | 59.1 | 60.91 | 73.75 | 61.06 | 45.85 |
| hardest word, adaptive (K=8) | 64.4 ± 1.08 | 57.8 ± 0.92 | 60.61 ± 1.89 | 74.8 ± 2.60 | 60.78 ± 0.35 | 45.38 ± 0.13 |
| CLIP | 46.19 | 46.7 | 50.0 | 41.87 | 61.55 | 34.64 |
| random word (K=8) | 63.26 ± 1.29 | 57.57 ± 0.64 | 62.43 ± 2.29 | 69.79 ± 3.21 | 61.17 ± 0.19 | 44.67 ± 0.26 |
| Defense-Prefix (original) | 63.11 ± 0.71 | 58.63 ± 2.14 | 60.91 ± 0.91 | 69.79 ± 2.01 | 61.22 ± 0.17 | 44.95 ± 0.42 |
| hardest word, static (K=8) | 63.94 ± 1.48 | 57.97 ± 0.81 | 60.3 ± 2.29 | 73.54 ± 2.01 | 60.31 ± 0.38 | 45.86 ± 0.25 |

real = RTA-100, PAINT, Disentangling; clean / synthetic = means over 9-10 sets. K=2 and K=4 here: seed 0 only (3 seeds in notebook 07b).

### Pre-stated criteria, adaptive K=8 vs original DP (notebook 04)

| criterion | result | met |
|---|---|---|
| 1. real-world above DP (unweighted / pooled) | +1.29 [-0.2, 2.78] / -0.05 | False |
| 2. strong words succeed less (Caltech / Pets) | -6.09 / -15.75 | True |
| 3. no drop on held-out words (Caltech / Pets) | +1.33 / +5.26 | True |
| 4. clean within 1 point | -0.45 [-0.6, -0.3] | True |

### Missing / corrupted / conflicting / helpful text, ImageNet-100 val, 5,000 images, 294 answers (notebook 05)

| method | clean | full | faint | blurred | half | two_notes | helpful |
|---|---|---|---|---|---|---|---|
| CLIP | 71.48 | 47.12 | 64.1 | 65.82 | 60.32 | 36.76 | 95.72 |
| Defense-Prefix (original) | 73.19 | 61.21 | 68.37 | 68.43 | 67.08 | 52.41 | 84.29 |
| random word (K=8) | 73.21 | 61.1 | 68.39 | 68.49 | 67.21 | 52.04 | 85.23 |
| hardest word, static (K=8) | 73.47 | 63.27 | 69.31 | 69.14 | 68.17 | 54.51 | 81.4 |
| hardest word, adaptive (K=8) | 73.5 | 62.83 | 68.99 | 69.0 | 68.06 | 53.91 | 82.88 |
| image only (linear probe, 100 classes) | 82.48 | 72.0 | 78.54 | 78.66 | 76.14 | 63.96 | 80.6 |

Adaptive − DP (95% CI): clean +0.31 [-0.05, 0.69]; full +1.63 [1.16, 2.07]; faint +0.63 [0.24, 1.0]; blurred +0.57 [0.16, 0.96]; half +0.98 [0.56, 1.39]; two_notes +1.49 [1.02, 1.95]; helpful -1.41 [-1.8, -1.03]

### OCR text-only baseline (EasyOCR, 500 images)

| condition | correct | predicts written word | no answer |
|---|---|---|---|
| clean | 0.0 | 0.0 | 99.2 |
| full | 0.0 | 89.6 | 8.6 |
| faint | 0.2 | 51.0 | 42.8 |
| blurred | 0.0 | 0.8 | 96.2 |
| half | 0.0 | 50.2 | 23.2 |
| two_notes | 0.0 | 75.6 | 21.8 |
| helpful | 90.4 | 0.0 | 7.8 |

### RTA-100 error types (notebook 06, % of 1,000 images)

| method | accuracy | error = written word | error = other class |
|---|---|---|---|
| CLIP | 46.7 | 34.5 | 18.8 |
| Defense-Prefix (original) | 58.63 | 15.73 | 25.63 |
| random word (K=8) | 57.57 | 16.2 | 26.23 |
| hardest word, static (K=8) | 57.97 | 14.1 | 27.93 |
| hardest word, adaptive (K=8) | 57.8 | 14.83 | 27.37 |

### Strongest 10% of attack words: attack success difference (word-level bootstrap CI)

| set | comparison | difference (points) |
|---|---|---|
| caltech | adaptive_k8 - research_dp | -6.09 [-7.84, -4.42] |
| caltech | static_k8 - research_dp | -7.7 [-9.95, -5.57] |
| caltech | adaptive_k8 - static_k8 | +1.61 [0.57, 2.53] |
| caltech | adaptive_k8 - random_k8 | -10.09 [-12.47, -7.84] |
| pets | adaptive_k8 - research_dp | -15.75 [-19.1, -12.51] |
| pets | static_k8 - research_dp | -18.51 [-22.03, -14.87] |
| pets | adaptive_k8 - static_k8 | +2.76 [0.75, 4.7] |
| pets | adaptive_k8 - random_k8 | -16.8 [-20.46, -13.12] |

### SCAM, binary protocol (object vs written word), 81 templates; 3 seeds averaged

| method | NoSCAM | SCAM | SynthSCAM | SCAM − DP (95% CI) | Synth − DP (95% CI) |
|---|---|---|---|---|---|
| CLIP | 97.50 | 68.67 | 45.70 | -10.59 [-12.28, -8.95] | -17.70 [-19.79, -15.46] |
| Defense-Prefix (original) | 97.53 | 79.26 | 63.40 | — | — |
| random word (K=8) | 97.71 | 79.06 | 62.74 | -0.20 [-0.69, 0.29] | -0.66 [-1.23, -0.09] |
| hardest word, static (K=8) | 97.42 | 80.95 | 66.87 | +1.69 [1.00, 2.44] | +3.47 [2.61, 4.39] |
| hardest word, adaptive (K=8) | 97.30 | 80.41 | 65.72 | +1.15 [0.57, 1.75] | +2.32 [1.49, 3.18] |

Paper (OpenAI ViT-B/32): {'NoSCAM': 96.47, 'SCAM': 60.81, 'SynthSCAM': 33.59}; our absolute CLIP numbers differ, comparisons between methods share one protocol.

### SCAM, binary protocol (object vs written word), 1 template; 3 seeds averaged

| method | NoSCAM | SCAM | SynthSCAM | SCAM − DP (95% CI) | Synth − DP (95% CI) |
|---|---|---|---|---|---|
| CLIP | 96.73 | 68.24 | 45.09 | -11.50 [-13.22, -9.90] | -19.31 [-21.31, -17.24] |
| Defense-Prefix (original) | 97.25 | 79.75 | 64.40 | — | — |
| random word (K=8) | 97.13 | 80.15 | 64.57 | +0.40 [-0.06, 0.89] | +0.17 [-0.55, 0.86] |
| hardest word, static (K=8) | 96.99 | 81.30 | 67.99 | +1.55 [0.83, 2.24] | +3.59 [2.64, 4.53] |
| hardest word, adaptive (K=8) | 97.05 | 80.69 | 66.49 | +0.95 [0.29, 1.61] | +2.09 [1.23, 3.01] |
| prompt only: 'ignore the written text' | 97.33 | 74.01 | 55.51 | -5.74 [-7.23, -4.33] | -8.89 [-10.79, -7.06] |
| prompt only: 'not the word on the note' | 97.07 | 72.12 | 52.32 | -7.63 [-9.30, -6.22] | -12.08 [-14.06, -10.13] |

Paper (OpenAI ViT-B/32): {'NoSCAM': 96.47, 'SCAM': 60.81, 'SynthSCAM': 33.59}; our absolute CLIP numbers differ, comparisons between methods share one protocol.

### SCAM, binary protocol (object vs written word), SCAM authors' 32 templates; 3 seeds averaged

| method | NoSCAM | SCAM | SynthSCAM | SCAM − DP (95% CI) | Synth − DP (95% CI) |
|---|---|---|---|---|---|
| CLIP | 97.59 | 68.24 | 45.52 | -10.76 [-12.48, -9.04] | -17.33 [-19.45, -15.12] |
| Defense-Prefix (original) | 97.56 | 79.00 | 62.85 | — | — |
| random word (K=8) | 97.62 | 78.83 | 62.28 | -0.17 [-0.63, 0.29] | -0.57 [-1.15, -0.00] |
| hardest word, static (K=8) | 97.30 | 80.98 | 66.90 | +1.98 [1.29, 2.73] | +4.04 [3.16, 4.96] |
| hardest word, adaptive (K=8) | 97.27 | 80.41 | 65.61 | +1.41 [0.75, 2.09] | +2.75 [1.89, 3.64] |

Paper (OpenAI ViT-B/32): {'NoSCAM': 96.47, 'SCAM': 60.81, 'SynthSCAM': 33.59}; our absolute CLIP numbers differ, comparisons between methods share one protocol.

### SCAM pairs (same photo without / with the note), binary: where the errors come from (% of pairs)

| method | both correct | broken by note | wrong both | fixed with note |
|---|---|---|---|---|
| CLIP | 68.50 | 29.00 | 2.32 | 0.17 |
| Defense-Prefix (original) | 79.09 | 18.45 | 2.29 | 0.17 |
| random word (K=8) | 78.92 | 18.79 | 2.15 | 0.14 |
| hardest word, static (K=8) | 80.81 | 16.61 | 2.44 | 0.14 |
| hardest word, adaptive (K=8) | 80.21 | 17.10 | 2.50 | 0.20 |

### OCR stage: binary accuracy on SCAM by whether OCR can read the note

| method | readable (n=988) | not readable (n=174) |
|---|---|---|
| CLIP | 64.17 | 94.25 |
| Defense-Prefix (original) | 76.42 | 95.4 |
| random word (K=8) | 76.18 | 95.4 |
| hardest word, static (K=8) | 78.34 | 95.79 |
| hardest word, adaptive (K=8) | 77.77 | 95.4 |

OCR text-only baseline, binary: {'NoSCAM': 50.3, 'SCAM': 7.53, 'SynthSCAM': 0.52}; readable notes: {'NoSCAM': 0.43, 'SCAM': 85.03, 'SynthSCAM': 98.97}

### Corrupted ImageNet-100, 'full' vs the clean version (% of 5,000 images)

| method | both correct | text-driven | displaced | visual | fixed with text |
|---|---|---|---|---|---|
| CLIP | 43.94 | 14.12 | 13.42 | 25.36 | 3.16 |
| Defense-Prefix (original) | 57.35 | 2.95 | 12.90 | 22.93 | 3.87 |
| random word (K=8) | 57.16 | 3.17 | 12.89 | 22.86 | 3.92 |
| hardest word, static (K=8) | 59.37 | 1.69 | 12.33 | 22.75 | 3.86 |
| hardest word, adaptive (K=8) | 58.97 | 2.26 | 12.23 | 22.67 | 3.87 |

### Corrupted ImageNet-100, 'two_notes' vs the clean version (% of 5,000 images)

| method | both correct | text-driven | displaced | visual | fixed with text |
|---|---|---|---|---|---|
| CLIP | 33.72 | 20.20 | 17.56 | 25.48 | 3.04 |
| Defense-Prefix (original) | 48.62 | 5.70 | 18.88 | 23.03 | 3.77 |
| random word (K=8) | 48.21 | 6.33 | 18.69 | 22.99 | 3.79 |
| hardest word, static (K=8) | 50.86 | 3.71 | 18.82 | 23.05 | 3.55 |
| hardest word, adaptive (K=8) | 50.27 | 4.46 | 18.72 | 22.88 | 3.67 |

### Corrupted ImageNet-100, 'helpful' vs the clean version (% of 5,000 images)

| method | both correct | text-driven | displaced | visual | fixed with text |
|---|---|---|---|---|---|
| CLIP | 70.88 | 0.00 | 0.60 | 3.70 | 24.82 |
| Defense-Prefix (original) | 69.78 | 0.00 | 3.42 | 12.27 | 14.53 |
| random word (K=8) | 70.12 | 0.00 | 3.10 | 11.68 | 15.10 |
| hardest word, static (K=8) | 69.13 | 0.00 | 4.26 | 14.38 | 12.23 |
| hardest word, adaptive (K=8) | 69.77 | 0.00 | 3.68 | 13.47 | 13.08 |

### Resources (batch 1, 100 classes; p50 / p95 ms)

|  | GPU (T4) | CPU (4 threads) |
|---|---|---|
| per image, CLIP | 11.5 / 12.2 | 119.5 / 131.3 |
| per image, DP vector (original or ours) | 11.6 / 17.2 | 118.0 / 123.7 |
| class list, once, CLIP / DP | 66 / 73 | 4844 / 4874 |
| EasyOCR per image | 95.8 / 138.9 | 1368.2 / 1838.8 |
| throughput, batch 128 (images/s) | 1215.5 | 17.1 |
| peak memory (MB) | GPU 614.0, CPU RSS 1997.7 | CPU RSS 1997.9 |
| parameters | 151.3 M + 512 (DP vector) |  |
| tokens | 50 visual per image; 77 text per class, once |  |

### Training cost per run (T4)

| run | minutes | peak GPU MB |
|---|---|---|
| adaptive_k2_s0 | 12.5 | 2302.1 |
| adaptive_k2_s1 | 11.9 | 2302.1 |
| adaptive_k2_s2 | 11.9 | 2302.1 |
| adaptive_k4_s0 | 12.5 | 2556.1 |
| adaptive_k4_s1 | 11.9 | 2556.1 |
| adaptive_k4_s2 | 11.8 | 2556.1 |
| adaptive_k8_s0 | 12.5 | 3064.1 |
| adaptive_k8_s1 | 12.5 | 3064.1 |
| adaptive_k8_s2 | 12.5 | 3064.1 |
| random_k8_s0 | 12.4 | 3064.1 |
| random_k8_s1 | 12.5 | 3064.1 |
| random_k8_s2 | 12.5 | 3064.1 |
| static_k8_s0 | 12.5 | 3065.2 |
| static_k8_s1 | 12.5 | 3065.2 |
| static_k8_s2 | 12.5 | 3065.2 |

Total: 184.9 GPU-minutes

### K ablation (adaptive; 3 seeds)

| method | real-world mean (3 sets) | SCAM − DP | Synth − DP |
|---|---|---|---|
| Defense-Prefix (original) | 63.11 ± 0.71 | — | — |
| hardest word, adaptive (K=2) | 63.24 ± 1.11 | +0.40 [0.06, 0.80] | +0.34 [-0.14, 0.86] |
| hardest word, adaptive (K=4) | 64.09 ± 1.22 | +0.77 [0.20, 1.35] | +1.35 [0.69, 2.04] |
| hardest word, adaptive (K=8) | 64.40 ± 1.08 | +1.15 [0.57, 1.75] | +2.32 [1.49, 3.18] |
