"""Experiment 2: low-data regime — train on only 2k examples, test on 10k.
Weight-tied looping should show its inductive-bias advantage here."""
import importlib.util, json, os, torch
spec = importlib.util.spec_from_file_location("lt", os.path.join(os.path.dirname(os.path.abspath(__file__)), "looped_transformer.py"))
lt = importlib.util.module_from_spec(spec); spec.loader.exec_module(lt)

dev = "mps" if torch.backends.mps.is_available() else "cpu"
train = lt.make_split(2_000, 1); test = lt.make_split(10_000, 2)
base = dict(d=128, heads=4, depth=5, dropout=0.1)
variants = {
    "A_baseline_5layer": {**base, "n_loops": 1, "tie": True},
    "B_loop_x2_tied":    {**base, "n_loops": 2, "tie": True},
    "C_loop_x2_untied":  {**base, "n_loops": 2, "tie": False},
}
results = {}
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_exp2_lowdata.jsonl"), "w") as log:
    for name, cfg in variants.items():
        results[name] = lt.run_variant(name + "__exp2", cfg, train, test, dev, 15000, 256, 2e-3, log)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_exp2_lowdata.json")
json.dump(results, open(out, "w"), indent=2)
print(json.dumps({k: {"acc": v["final_test_acc"], "best": v["best_test_acc"], "params": v["params"]} for k, v in results.items()}, indent=2))
