"""Write grid.jsonl: 12 short new runs (100 steps; 4 schedules x width 16 at lr 0.01 and 0.04, width 32 at lr 0.02)
with their expected final validation loss, for the reproduce script."""
import json, os, shlex
PACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = {json.loads(l)["tag"]: json.loads(l) for l in open(os.path.join(PACK, "runs", "new.jsonl"))}
lines = [l.rstrip("\n").split("\t") for l in open(os.path.join(PACK, "runs", "grids", "new_sched.txt")) if l.strip()]
want = [f"ec_{s}_T100_d{d}_lr{lr}" for s in ("const", "wsd20", "linear", "cos") for d, lr in ((16, 0.01), (16, 0.04), (32, 0.02))]
with open(os.path.join(PACK, "grid.jsonl"), "w") as g:
    for tag, argstr in lines:
        if tag not in want:
            continue
        toks = shlex.split(argstr)
        args = {}
        for i in range(0, len(toks), 2):
            k, v = toks[i][2:], toks[i + 1]
            if k in ("device", "threads"):
                continue
            args[k] = "fineweb_v1024" if k == "data" else (float(v) if "." in v else int(v)) if v.replace(".", "").isdigit() else v
        g.write(json.dumps(dict(tag=tag, args=args, expected_val_loss=rows[tag]["val_loss"])) + "\n")
print(sum(1 for _ in open(os.path.join(PACK, "grid.jsonl"))), "rows in grid.jsonl")
