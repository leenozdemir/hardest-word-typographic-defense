"""Rebuild the report's tables from the saved results (no GPU, no model; standard library only).

  python reproduce_tables.py            -> prints the tables and writes results/tables.md

Each results/<notebook>/ folder holds the raw outputs of one Kaggle notebook (summaries + per-image predictions).
A table is skipped, with a note, when its folder is missing. To regenerate the raw outputs themselves, run the
notebooks in notebooks/ in order (see README).
"""
import csv
import json
import os

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
OUT = []
M = ["clip", "research_dp", "random_k8", "static_k8", "adaptive_k8"]
NAMES = {"clip": "CLIP", "research_dp": "Defense-Prefix (original)", "random_k8": "random word (K=8)",
         "static_k8": "hardest word, static (K=8)", "adaptive_k8": "hardest word, adaptive (K=8)",
         "adaptive_k2": "hardest word, adaptive (K=2)", "adaptive_k4": "hardest word, adaptive (K=4)",
         "prompt_ignore": "prompt only: 'ignore the written text'", "prompt_not": "prompt only: 'not the word on the note'"}


def load(*p):
    path = os.path.join(R, *p)
    return json.load(open(path)) if os.path.exists(path) else None


def table(title, header, rows, note=""):
    OUT.append(f"\n### {title}\n")
    OUT.append("| " + " | ".join(header) + " |")
    OUT.append("|" + "---|" * len(header))
    OUT.extend("| " + " | ".join(str(c) for c in r) + " |" for r in rows)
    if note:
        OUT.append(f"\n{note}")


def ci(d):
    return f"{d['diff']:+.2f} [{d['ci95'][0]:.2f}, {d['ci95'][1]:.2f}]"


def main():
    s = load("07b", "scam_extra_results.json")
    if s:
        for setup, label in (("t81", "81 templates"), ("t1", "1 template"), ("scam", "SCAM authors' 32 templates")):
            if setup not in s["accuracy"]:
                continue
            acc, dif = s["accuracy"][setup], s["diff_vs_research_dp"][setup]
            methods = [m for m in M + ["prompt_ignore", "prompt_not"] if m in acc["SCAM"]]
            rows = []
            for m in methods:
                r = [NAMES[m]]
                for t in ("NoSCAM", "SCAM", "SynthSCAM"):
                    r.append(f"{acc[t][m]['binary']:.2f}")
                r += [ci(dif[t][m]["binary"]) if m in dif[t] else "—" for t in ("SCAM", "SynthSCAM")]
                rows.append(r)
            table(f"SCAM, binary protocol (object vs written word), {label}; 3 seeds averaged",
                  ["method", "NoSCAM", "SCAM", "SynthSCAM", "SCAM − DP (95% CI)", "Synth − DP (95% CI)"], rows,
                  f"Paper (OpenAI ViT-B/32): {s['paper_openai_vitb32_binary']}; our absolute CLIP numbers differ, "
                  "comparisons between methods share one protocol.")
        dec = s["decomposition"]["t81"]["SCAM"]
        table("SCAM pairs (same photo without / with the note), binary: where the errors come from (% of pairs)",
              ["method", "both correct", "broken by note", "wrong both", "fixed with note"],
              [[NAMES[m]] + [f"{dec[m]['binary'][k]:.2f}" for k in ("both_correct", "broken_by_note", "wrong_both", "fixed_with_note")]
               for m in M])
        o = s.get("ocr")
        if o:
            b = o["binary_by_readability"]["t81"]["SCAM"]
            table("OCR stage: binary accuracy on SCAM by whether OCR can read the note",
                  ["method", f"readable (n={b['clip']['n_readable']})", f"not readable (n={b['clip']['n_not']})"],
                  [[NAMES[m], b[m]["readable"], b[m]["not_readable"]] for m in M],
                  f"OCR text-only baseline, binary: {o['text_only_binary']}; readable notes: {o['readable_rate']}")
    c = load("07b", "corrupted_decomposition.json")
    if c:
        cat = c["categories"]
        for cond in ("full", "two_notes", "helpful"):
            table(f"Corrupted ImageNet-100, '{cond}' vs the clean version (% of 5,000 images)",
                  ["method", "both correct", "text-driven", "displaced", "visual", "fixed with text"],
                  [[NAMES[m]] + [f"{cat[m][cond][k]:.2f}" for k in ("both_correct", "text_driven", "displaced", "visual", "fixed_with_text")]
                   for m in M])
    lat = {k: load("07b", f"latency_{k}.json") for k in ("model_cuda", "model_cpu", "ocr_cuda", "ocr_cpu")}
    if all(lat.values()):
        g, p = lat["model_cuda"], lat["model_cpu"]
        f = lambda x: f"{x['p50_ms']:.1f} / {x['p95_ms']:.1f}"
        table("Resources (batch 1, 100 classes; p50 / p95 ms)", ["", "GPU (T4)", "CPU (4 threads)"], [
            ["per image, CLIP", f(g["per_image_clip"]), f(p["per_image_clip"])],
            ["per image, DP vector (original or ours)", f(g["per_image_dp"]), f(p["per_image_dp"])],
            ["class list, once, CLIP / DP", f"{g['class_list_once_clip']['p50_ms']:.0f} / {g['class_list_once_dp']['p50_ms']:.0f}",
             f"{p['class_list_once_clip']['p50_ms']:.0f} / {p['class_list_once_dp']['p50_ms']:.0f}"],
            ["EasyOCR per image", f(lat["ocr_cuda"]["ocr_per_image"]), f(lat["ocr_cpu"]["ocr_per_image"])],
            ["throughput, batch 128 (images/s)", g["batch128_images_per_s"], p["batch128_images_per_s"]],
            ["peak memory (MB)", f"GPU {g['peak_gpu_mem_mb']}, CPU RSS {g['peak_cpu_rss_mb']}", f"CPU RSS {p['peak_cpu_rss_mb']}"],
            ["parameters", f"{g['params_M']} M + {g['dp_vector_params']} (DP vector)", ""],
            ["tokens", f"{g['visual_tokens_per_image']} visual per image; {g['text_positions_per_class']} text per class, once", ""]])
    tc = os.path.join(R, "07b", "training_cost.csv")
    if os.path.exists(tc):
        rows = list(csv.DictReader(open(tc)))
        table("Training cost per run (T4)", ["run", "minutes", "peak GPU MB"],
              [[r[""], r["train_min"], r["peak_gpu_mb"]] for r in rows],
              f"Total: {sum(float(r['train_min']) for r in rows):.1f} GPU-minutes")
    k = load("07b", "k_eval", "quick_eval_summary.json")
    sk = load("07b", "scam_k_results.json")
    if k and sk:
        groups = {}
        for run, v in k.items():
            m = "research_dp" if run.startswith("research") else run.rsplit("_s", 1)[0]
            groups.setdefault(m, []).append(v["real_mean"])
        mean_sd = lambda xs: f"{sum(xs) / len(xs):.2f} ± {(sum((x - sum(xs) / len(xs)) ** 2 for x in xs) / max(1, len(xs) - 1)) ** 0.5:.2f}"
        d = sk["diff_vs_research_dp"]["t81"]
        table("K ablation (adaptive; 3 seeds)", ["method", "real-world mean (3 sets)", "SCAM − DP", "Synth − DP"],
              [[NAMES.get(m, m), mean_sd(groups[m]),
                ci(d["SCAM"][m]["binary"]) if m in d["SCAM"] else "—", ci(d["SynthSCAM"][m]["binary"]) if m in d["SynthSCAM"] else "—"]
               for m in ("research_dp", "adaptive_k2", "adaptive_k4", "adaptive_k8") if m in groups])
    missing = [n for n in ("03", "04", "05", "06", "07") if not os.path.isdir(os.path.join(R, n))]
    if missing:
        OUT.append(f"\n_Not rebuilt here (raw outputs not in results/): notebooks {', '.join(missing)}._")
    text = "\n".join(OUT)
    open(os.path.join(R, "tables.md"), "w").write("# Tables rebuilt from saved results\n" + text + "\n")
    print(text)


if __name__ == "__main__":
    main()
