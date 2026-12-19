"""EasyOCR text of every SCAM image (notebook 07b). Writes {file: "recognised text"} and the time per image.
Usage: python ocr_scam.py SCAM_DIR OUT_JSON"""
import json, os, sys, time
import easyocr, torch

root, out = sys.argv[1], sys.argv[2]
meta = json.load(open(os.path.join(root, "meta.json")))
reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available(), verbose=False)
res, ts = {}, []
for i, m in enumerate(meta):
    t0 = time.perf_counter()
    res[m["file"]] = " ".join(t for _, t, _ in reader.readtext(os.path.join(root, m["file"])))
    ts.append(time.perf_counter() - t0)
    if i % 500 == 0:
        print(f"{i}/{len(meta)}  {sum(ts):.0f}s", flush=True)
json.dump(res, open(out, "w"))
ts.sort()
print(f"done: {len(res)} images, median {1000 * ts[len(ts) // 2]:.1f} ms, p95 {1000 * ts[int(0.95 * len(ts))]:.1f} ms")
