"""IKEA ASM from its shared Google Drive folder: lists every file, then downloads all of them except depth / point-cloud
/ normal files (annotations first, then videos, then the rest). Finished files are skipped, so it can be run again.
usage: python ikea_asm_drive.py <out dir>
"""
import os, re, sys, time
import gdown

URL = "https://drive.google.com/drive/folders/1xkDp--QuUVxgl4oJjhCDb2FWNZTkYANq"
SKIP = re.compile(r"depth|point|pcd|normal|\.ply", re.I)
ONLY = re.compile(os.environ.get("IKEA_ONLY", "action_annotations|RGB_top|utility_files|camera_params"), re.I)   # what the AAG protocol needs
out = sys.argv[1]
import inspect
print("gdown", getattr(gdown, "__version__", "?"))
sig = inspect.signature(gdown.download_folder).parameters
kw = {k: v for k, v in dict(url=URL, output=out, quiet=True, use_cookies=False, skip_download=True, remaining_ok=True).items() if k in sig}
if "skip_download" not in sig:
    print("this gdown cannot list a folder without downloading it; update gdown"); sys.exit(3)
DKW = {"resume": True} if "resume" in inspect.signature(gdown.download).parameters else {}
try:
    files = gdown.download_folder(**kw)
except Exception as e:
    print("could not list the Drive folder:", repr(e)); sys.exit(2)
print(f"{len(files)} files in the Drive folder:")
for f in files:
    print("  ", f.path)


def rank(f):
    return 0 if re.search(r"annot|gt_|split|index|calib|json|txt|csv", f.path, re.I) else 1 if re.search(r"video", f.path, re.I) else 2


ok = bad = 0
for f in sorted(files, key=rank):
    if SKIP.search(f.path) or not ONLY.search(f.path):
        print("skipped:", f.path); continue
    if os.path.exists(f.local_path) and os.path.getsize(f.local_path) > 0:
        ok += 1; continue
    os.makedirs(os.path.dirname(f.local_path) or ".", exist_ok=True)
    for attempt in range(3):
        try:
            if gdown.download(id=f.id, output=f.local_path, quiet=True, **DKW):
                print("ok", f.path, f"{os.path.getsize(f.local_path) / 1e9:.2f} GB", flush=True); ok += 1; break
        except Exception as e:
            print("error", f.path, repr(e)[:300], flush=True)
        time.sleep(30)
    else:
        print("FAILED (Drive quota or permission?):", f.path, flush=True); bad += 1
print(f"IKEA ASM: {ok} files present, {bad} failed")
