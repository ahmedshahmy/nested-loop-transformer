"""Generate paper figures from results (parses logs + JSONs).
Outputs: paper/fig_curves.png (multi-panel training curves)."""
import json, os, re, glob
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.join(HERE, "paper")

def parse_log(path):
    """-> {variant: [(step, loss, acc), ...]}"""
    out = {}
    pat = re.compile(r"\[([^\]]+)\] step\s+(\d+)/\d+\s+loss\s+([\d.]+)\s+(?:test_)?acc\s+([\d.]+)")
    if not os.path.exists(path): return out
    for line in open(path):
        m = pat.search(line)
        if m:
            v, step, loss, acc = m.group(1), int(m.group(2)), float(m.group(3)), float(m.group(4))
            out.setdefault(v, []).append((step, loss, acc))
    return out

def hist_from_json(path, key):
    r = json.load(open(path))
    return [(h["step"], h["loss"], h["test_acc"]) for h in r[key]["history"]]

data = {}
for lg in ("multiseed_run.log", "v2_nested_run.log", "fair_run.log", "submission_run.log", "train_run.log", "v2_s4_16k.log"):
    for k, v in parse_log(os.path.join(HERE, lg)).items():
        data.setdefault(k, []).extend(v)
# dedupe+sort
for k in data: data[k] = sorted(set(data[k]))

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
colors = {"base5": "tab:blue", "base5_16k": "tab:blue", "v2G2nested": "tab:green",
          "abl_passemb_only": "tab:red", "abl_rezero_only": "tab:orange"}

# Panel 1: v2 nested seeds vs base5 seeds (8k)
ax = axes[0]
for k in sorted(data):
    if k.startswith("v2G2nested_s") or k == "v2_G2_nested_p307":
        ax.plot([p[0] for p in data[k]], [p[2] for p in data[k]], color="tab:green", lw=1.5,
                label="v2 nested (5 seeds)" if k in ("v2_G2_nested_p307",) else None)
    if k.startswith("base5_s"):
        ax.plot([p[0] for p in data[k]], [p[2] for p in data[k]], color="tab:blue", lw=1.2, alpha=0.7,
                label="baseline 5-layer" if k == "base5_s0" else None)
ax.set_xlabel("step"); ax.set_ylabel("test acc"); ax.set_ylim(0, 1.02)
ax.set_title("p=307, 8k steps: v2 nested vs baseline"); ax.grid(alpha=0.3); ax.legend(fontsize=8)

# Panel 2: ablation 2x2
ax = axes[1]
abl = {"neither (v1)": ("train_run.log", "B_loop_x2_tied"), }
# v1 from train_run? v1 nested G2 p307 was in exp3_run? no — nested_loop logs: nested_G2_p307.log
for k, v in parse_log(os.path.join(HERE, "nested_G2_p307.log")).items():
    data.setdefault("abl_neither_v1", []).extend(sorted(set(v)))
series = [("abl_neither_v1", "neither (v1)", "tab:gray"),
          ("abl_rezero_only", "ReZero only", "tab:orange"),
          ("abl_passemb_only", "pass-emb only", "tab:red"),
          ("v2_G2_nested_p307", "both (v2)", "tab:green")]
for key, label, c in series:
    if key in data:
        pts = data[key]
        ax.plot([p[0] for p in pts], [p[2] for p in pts], color=c, lw=1.6, label=label)
ax.set_xlabel("step"); ax.set_ylabel("test acc"); ax.set_ylim(0, 1.02)
ax.set_title("Ablation (seed 0, p=307, 8k steps)"); ax.grid(alpha=0.3); ax.legend(fontsize=8)

# Panel 3: longer-budget baseline (16k) vs v2 (8k)
ax = axes[2]
for k in sorted(data):
    if k.startswith("base5_16k_s"):
        ax.plot([p[0] for p in data[k]], [p[2] for p in data[k]], color="tab:blue", lw=1.2, alpha=0.8,
                label="baseline @16k steps" if k == "base5_16k_s0" else None)
    if k == "v2_G2_nested_p307":
        ax.plot([p[0] for p in data[k]], [p[2] for p in data[k]], color="tab:green", lw=1.8, label="v2 nested @8k steps")
    if k == "v2G2nested_s4_16k":
        ax.plot([p[0] for p in data[k]], [p[2] for p in data[k]], color="tab:green", lw=1.2, ls="--", label="v2 nested, hard seed 4 @16k")
ax.axvline(8000, color="k", ls=":", lw=0.8); ax.text(8050, 0.05, "v2 budget ends", fontsize=7)
ax.set_xlabel("step"); ax.set_ylabel("test acc"); ax.set_ylim(0, 1.02)
ax.set_title("Longer-budget baseline (seeds 0-2)"); ax.grid(alpha=0.3); ax.legend(fontsize=8)

fig.suptitle("Nested halving loop schedule — training dynamics (modular addition a+b mod 307)", y=1.02)
fig.tight_layout()
out = os.path.join(PAPER, "fig_curves.png")
fig.savefig(out, dpi=150, bbox_inches="tight")
print("saved", out)
print("variants parsed:", {k: len(v) for k, v in sorted(data.items())})
