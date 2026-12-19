"""Export SCAM (HF: BLISS-e-V/SCAM, CC BY-NC 4.0) to a folder: original image bytes + meta.json.
Run OUTSIDE the Defense-Prefix repo (its local `datasets` package hides the Hugging Face library)."""
import io, json, os, sys, zipfile
from datasets import load_dataset, Image as HFImage
from PIL import Image

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
ds = load_dataset("BLISS-e-V/SCAM", split="train")
print(ds)
raw = ds.cast_column("image", HFImage(decode=False))
cols = [c for c in ds.column_names if c != "image"]
meta, zips = [], {}
for i, row in enumerate(raw):
    b = row["image"]["bytes"]
    if b is None:
        path = row["image"]["path"]
        if path.startswith("zip://"):  # 'zip://images/train/X.jpg::/.../images.zip': read the member as-is
            member, archive = path[len("zip://"):].split("::", 1)
            if archive not in zips:
                zips[archive] = zipfile.ZipFile(archive)
            b = zips[archive].read(member)
        elif os.path.exists(path):
            b = open(path, "rb").read()
        else:  # last resort: decoded pixels, saved losslessly
            buf = io.BytesIO(); ds[i]["image"].save(buf, format="PNG"); b = buf.getvalue()
    fmt = (Image.open(io.BytesIO(b)).format or "png").lower().replace("jpeg", "jpg")
    f = f"{i:05d}.{fmt}"
    open(os.path.join(out, f), "wb").write(b)
    meta.append({"file": f, **{c: row[c] for c in cols}})
json.dump(meta, open(os.path.join(out, "meta.json"), "w"))
print(len(meta), "rows exported; columns:", cols, "| first:", meta[0])
