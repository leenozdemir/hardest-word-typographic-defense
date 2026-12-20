# Learned prefix vectors

Each `dp_token.pt` file holds **one learned word vector**: a tensor of shape 1 × 512 (fp16, 2.6 KB). It is
inserted in place of the placeholder word "*" in every class prompt ("a photo of a * mug."). That vector **is**
the Defense-Prefix defense. CLIP itself stays frozen and unchanged.

"Token" here means a word position in CLIP's text input, as in the Defense-Prefix paper ("learned token"). These
files are **not** passwords, API keys or access tokens; they contain only 512 numbers.

| folder | what | origin |
|---|---|---|
| `research/dp_seed{0,1,2}/` | original Defense-Prefix (one random word per training image), 3 seeds | research project, tag `v1.0-report` |
| `practical/<select>_k<K>_s<seed>/` | ours: trained on the hardest of K candidate words per image; `select` = random (control), static (chosen once by plain CLIP) or adaptive (chosen at every step) | notebooks 03 and 07b |
| `research_dp_s0.pt`, `static_k8_s0.pt` | copies of `research/dp_seed0` and `practical/static_k8_s0`, read by the demo | |

Each folder also holds `train_log.json` (arguments, seed, per-epoch losses, training time, peak GPU memory). The
practical runs also hold `picks.pt` (which candidate was used for each image in the last epoch).

Load one:

```python
import torch
v = torch.load("prefix_vectors/practical/static_k8_s0/dp_token.pt")   # tensor (1, 512)
```
