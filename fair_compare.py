"""Fair comparison vs mainstream architectures — same task (p=307), same data (120k),
same steps (8k), same batch/lr/seed. Controls for the nested-loop results.
  base5   : plain 5-layer transformer (mainstream, 1.07M)
  plain10 : 10-layer transformer, all weights distinct (mainstream-deep, ~2.0M)
            — parameter-matched control for the looped models (2.01-2.06M)
"""
import importlib.util, json, os, torch
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("lt", os.path.join(HERE, "looped_transformer.py"))
lt = importlib.util.module_from_spec(spec); spec.loader.exec_module(lt)

lt.P = 307; lt.OP_TOKEN = 307; lt.NUM_TOKENS = 307
dev = "mps" if torch.backends.mps.is_available() else "cpu"
train = lt.make_split(120_000, 1); test = lt.make_split(10_000, 2)
class L:
    def __init__(s, p): s.f = open(p, "a")
    def write(s, x): s.f.write(x); s.f.flush()
    def flush(s): s.f.flush()

variants = {
    "base5_p307":   dict(d=128, heads=4, depth=5, n_loops=1, tie=True,  dropout=0.1),
    "plain10_p307": dict(d=128, heads=4, depth=5, n_loops=2, tie=False, dropout=0.1),
}
res = {}
log = L(os.path.join(HERE, "results_fair.jsonl"))
for name, cfg in variants.items():
    res[name] = lt.run_variant(name, cfg, train, test, dev, 8000, 512, 3e-3, log)
json.dump(res, open(os.path.join(HERE, "results_fair.json"), "w"), indent=2)
print(json.dumps({k: {"acc": v["final_test_acc"], "best": v["best_test_acc"], "params": v["params"]} for k, v in res.items()}, indent=2))
