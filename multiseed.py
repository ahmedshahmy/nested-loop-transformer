"""Exp 7 — multi-seed validation: baseline 5-layer vs v2 nested-loop (G2), p=307, 8k steps.
Seed varies model init + batch order only (data splits are fixed-seed for comparability)."""
import importlib.util, json, os, torch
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

seeds = [1, 2]
out = {}
for seed in seeds:
    out[str(seed)] = {}
    torch.manual_seed(seed)
    r = lt.run_variant(f"base5_s{seed}", dict(d=128, heads=4, depth=5, n_loops=1, tie=True, dropout=0.1),
                       train, test, dev, 8000, 512, 3e-3, L())
    out[str(seed)]["base5"] = {"acc": r["final_test_acc"], "best": r["best_test_acc"], "params": r["params"]}
    r = v2.train_eval(f"v2G2nested_s{seed}", 2, "nested", 307, 120_000, 10_000, 8000, 512, 3e-3, dev, seed=seed)
    out[str(seed)]["v2G2nested"] = {"acc": r["final_test_acc"], "best": r["best_test_acc"], "params": r["params"]}
# include seed-0 results from earlier runs
out["0"] = {"base5": {"acc": 0.7047, "best": 0.7047, "params": 1071156},
            "v2G2nested": {"acc": 1.0, "best": 1.0, "params": 2063816}}
json.dump(out, open(os.path.join(HERE, "results_multiseed.json"), "w"), indent=2)
print(json.dumps(out, indent=2))
