"""Submission-quality experiments:
  1) Ablations (2x2): pass-emb x ReZero, seed 0, p=307, 8k steps
     - pass-emb only  (gate_init=1.0, no ReZero)
     - ReZero only    (gate_init=0.0, no pass-emb)
     (neither = v1 1.4%; both = v2 100% — already have)
  2) Extended seeds 3,4: v2 nested + base5 (p=307, 8k)
  3) Longer-budget baseline: base5 @ 16k steps, seeds 0,1,2
Writes results_submission.json (full histories included).
"""
import importlib.util, json, os, re, torch
HERE = os.path.dirname(os.path.abspath(__file__))
def _load(n, f):
    spec = importlib.util.spec_from_file_location(n, os.path.join(HERE, f))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
lt = _load("lt", "looped_transformer.py")
v2 = _load("v2", "v2_improved.py")

lt.P = 307; lt.OP_TOKEN = 307; lt.NUM_TOKENS = 307
dev = "mps" if torch.backends.mps.is_available() else "cpu"
train = lt.make_split(120_000, 1); test = lt.make_split(10_000, 2)
class L:
    def write(self, x): pass
    def flush(self): pass
CFG5 = dict(d=128, heads=4, depth=5, n_loops=1, tie=True, dropout=0.1)
R = {}

print("=== 1) ABLATIONS (seed 0) ===", flush=True)
R["abl_passemb_only"] = v2.train_eval("abl_passemb_only", 2, "nested", 307, 120_000, 10_000,
                                       8000, 512, 3e-3, dev, pass_emb=True,  gate_init=1.0, seed=0)
R["abl_rezero_only"] = v2.train_eval("abl_rezero_only", 2, "nested", 307, 120_000, 10_000,
                                      8000, 512, 3e-3, dev, pass_emb=False, gate_init=0.0, seed=0)

print("=== 2) EXTENDED SEEDS 3,4 ===", flush=True)
for seed in (3, 4):
    torch.manual_seed(seed)
    r = lt.run_variant(f"base5_s{seed}", CFG5, train, test, dev, 8000, 512, 3e-3, L())
    R[f"base5_s{seed}"] = r
    r = v2.train_eval(f"v2G2nested_s{seed}", 2, "nested", 307, 120_000, 10_000, 8000, 512, 3e-3, dev, seed=seed)
    R[f"v2G2nested_s{seed}"] = r

print("=== 3) LONGER-BUDGET BASELINE (16k steps, seeds 0-2) ===", flush=True)
for seed in (0, 1, 2):
    torch.manual_seed(seed)
    r = lt.run_variant(f"base5_16k_s{seed}", CFG5, train, test, dev, 16000, 512, 3e-3, L())
    R[f"base5_16k_s{seed}"] = r

json.dump(R, open(os.path.join(HERE, "results_submission.json"), "w"), indent=2)
print("\n=== DONE ===")
print(json.dumps({k: {"acc": v["final_test_acc"], "best": v["best_test_acc"], "params": v["params"],
                      "secs": v["train_seconds"]} for k, v in R.items()}, indent=2))
