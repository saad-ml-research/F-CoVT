"""Ego-Exo4D: choose a subset of takes for keystep anticipation (fixed camera), from takes.json and the keystep labels.
Without --tasks: prints every task that has step labels (takes, hours, median length, steps), per split.
With --tasks "name,name,...": keeps those tasks' takes (labelled, with a best fixed camera), the longest --max_train
per task from train and the longest --max_val per task from validation, and writes one take uid per line to --out.
usage: python 00_pick.py /workspace/data/egoexo
       python 00_pick.py /workspace/data/egoexo --tasks "A,B,C" --max_train 60 --max_val 20 --out /workspace/data/egoexo/subset_uids.txt
"""
import argparse, collections, json, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--tasks", default="")
ap.add_argument("--max_train", type=int, default=60); ap.add_argument("--max_val", type=int, default=20)
ap.add_argument("--out", default="")
a = ap.parse_args()
takes = {t["take_uid"]: t for t in json.load(open(os.path.join(a.root, "takes.json")))}
ann = {s: json.load(open(os.path.join(a.root, "annotations", f"keystep_{f}.json")))["annotations"] for s, f in (("train", "train"), ("val", "val"))}
ok = lambda u: u in takes and takes[u].get("parent_task_name") and takes[u].get("best_exo") and takes[u].get("task_name")   # noqa: E731
per = collections.defaultdict(lambda: {"train": [], "val": []})
for s, A in ann.items():
    for u, v in A.items():
        if ok(u) and v.get("segments"):
            per[(takes[u]["parent_task_name"], takes[u]["task_name"])][s].append((u, float(takes[u]["duration_sec"]), len(v["segments"])))
if not a.tasks:
    print(f"{'family':12s} {'task':44s} {'train':>5s} {'val':>4s} {'hours':>6s} {'median min':>10s} {'steps/take':>10s}")
    for (fam, task), d in sorted(per.items(), key=lambda kv: (kv[0][0], -sum(x[1] for x in kv[1]["train"] + kv[1]["val"]))):
        allt = d["train"] + d["val"]
        print(f"{fam[:12]:12s} {task[:44]:44s} {len(d['train']):5d} {len(d['val']):4d} {sum(x[1] for x in allt) / 3600:6.1f} "
              f"{np.median([x[1] for x in allt]) / 60:10.1f} {np.mean([x[2] for x in allt]):10.1f}")
    tot = [x for d in per.values() for s in d for x in d[s]]
    print(f"all: {len(tot)} labelled takes with a fixed camera, {sum(x[1] for x in tot) / 3600:.0f} hours, {sum(x[2] for x in tot)} steps")
    raise SystemExit
want = [t.strip() for t in a.tasks.split(",")]
uids, H, N = [], 0.0, 0
for (fam, task), d in sorted(per.items()):
    if task not in want:
        continue
    row = []
    for s, cap in (("train", a.max_train), ("val", a.max_val)):
        keep = sorted(d[s], key=lambda x: -x[1])[:cap]
        uids += [x[0] for x in keep]; H += sum(x[1] for x in keep); N += sum(x[2] for x in keep)
        row.append(f"{s} {len(keep)} takes, {sum(x[1] for x in keep) / 3600:.1f} h, {sum(x[2] for x in keep)} steps, median {np.median([x[1] for x in keep]) / 60:.1f} min")
    print(f"{fam} / {task}: " + " | ".join(row))
missing = [t for t in want if t not in {k[1] for k in per}]
print(f"TOTAL: {len(uids)} takes, {H / 3600:.1f} hours, {N} steps" + (f" | NOT FOUND: {missing}" if missing else ""))
if a.out:
    open(a.out, "w").write("\n".join(uids) + "\n"); print("saved", a.out)
