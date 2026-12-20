"""
Nested-loop transformer — Ahamed's sketch, clarified 2026-12-19:
loops INSIDE loops with halving counts.
  G groups of 5 layers (G = total_layers / 5)
  level k (k=1 outermost .. G innermost) covers the first (G-k+1) groups
  and repeats 2^k times... equivalently per-group stated counts: first group 2^G, then 2^(G-1), ... , last 2^1.
  10 layers (G=2): first 5 x4, second 5 x2   ("loop x2, but first 5 loop 4 times")
  15 layers (G=3): 8, 4, 2

Two execution semantics:
  mode="flat"   : sequential — group0 x2^G, group1 x2^(G-1), ... (each group's passes contiguous)
  mode="nested" : true loop nest — outer x2 wraps everything, inside it x4 wraps first G-1 groups,
                  inside that x8 wraps first group, ... Effective passes multiply: group0 gets
                  2*4*8=64 (G=3), group1 gets 8, group2 gets 2.

Usage: python nested_loop.py --groups 2 --mode nested --mod 307 --steps 8000
"""
import argparse, json, os, time
import torch
import torch.nn as nn
import torch.nn.functional as F
import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("lt", os.path.join(HERE, "looped_transformer.py"))
lt = importlib.util.module_from_spec(spec); spec.loader.exec_module(lt)
Block, make_split, has_carry = lt.Block, lt.make_split, lt.has_carry

GROUP = 5  # layers per group (the sketch's "5 layer" boxes)

def flat_schedule(G):
    """group i (0-based) repeated 2^(G-i) times, contiguous."""
    sched = []
    for i in range(G):
        sched.extend([i] * (2 ** (G - i)))
    return sched

def _nested_level(k, G):
    """schedule for loop level k (1-based, k=1 outermost). Level k covers groups 0..G-k."""
    if k > G:
        return []
    body = _nested_level(k + 1, G) + [G - k]   # inner nest, then this level's last group once
    return body * (2 ** k)

def nested_schedule(G):
    return _nested_level(1, G)

def make_schedule(G, mode):
    s = flat_schedule(G) if mode == "flat" else nested_schedule(G)
    eff = [s.count(i) for i in range(G)]
    return s, eff

class NestedLoopTransformer(nn.Module):
    def __init__(self, d=128, heads=4, G=2, mode="nested", dropout=0.1, vocab=None, seq_len=3):
        super().__init__()
        self.groups = nn.ModuleList([nn.ModuleList([Block(d, heads, dropout) for _ in range(GROUP)])
                                     for _ in range(G)])
        sched, self.eff = make_schedule(G, mode)
        self.register_buffer("sched", torch.tensor(sched))
        self.n_group_passes = len(sched)
        self.tok_emb = nn.Embedding(vocab, d)
        self.pos_emb = nn.Embedding(seq_len, d)
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)
        self.apply(self._init)
    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02); nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)
    def forward(self, x):
        h = self.tok_emb(x) + self.pos_emb(torch.arange(x.size(1), device=x.device))
        for gi in self.sched.tolist():
            for blk in self.groups[gi]:
                h = blk(h)
        return self.head(self.ln_f(h))

def train_eval(name, G, mode, P, n_train, n_test, steps, batch, lr, device, seed=0):
    torch.manual_seed(seed)
    lt.P = P; lt.OP_TOKEN = P; lt.NUM_TOKENS = P
    vocab = P + 1
    train = make_split(n_train, 1); test = make_split(n_test, 2)
    model = NestedLoopTransformer(G=G, mode=mode, vocab=vocab).to(device)
    nparam = sum(p.numel() for p in model.parameters())
    x, s = train; xt, st = test
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    hist = []; best = 0.0; t0 = time.time()
    model.train()
    for step in range(1, steps + 1):
        idx = torch.randint(0, x.size(0), (batch,))
        xb = x[idx].to(device)
        loss = F.cross_entropy(model(xb)[:, -1], s[idx].to(device))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 500 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                acc = (model(xt.to(device))[:, -1].argmax(-1) == st.to(device)).float().mean().item()
            model.train(); best = max(best, acc)
            hist.append({"step": step, "loss": round(loss.item(), 4), "test_acc": round(acc, 4)})
            print(f"  [{name}] step {step:6d}/{steps}  loss {loss.item():.4f}  test_acc {acc:.4f}  ({time.time()-t0:.0f}s)", flush=True)
    model.eval()
    with torch.no_grad():
        pred = model(xt.to(device))[:, -1].argmax(-1).cpu()
        a, b = xt[:, 0], xt[:, 2]
        carry = has_carry(a, b)
        res = {"variant": name, "G": G, "mode": mode, "P": P, "params": nparam,
               "group_passes": model.n_group_passes, "effective_passes_per_group": model.eff,
               "final_test_acc": round((pred == st).float().mean().item(), 4),
               "best_test_acc": round(best, 4),
               "acc_with_carry": round((pred[carry] == st[carry]).float().mean().item(), 4),
               "acc_no_carry": round((pred[~carry] == st[~carry]).float().mean().item(), 4),
               "train_seconds": round(time.time() - t0), "history": hist}
    torch.save(model.state_dict(), os.path.join(HERE, f"ckpt_{name}.pt"))
    print(f"  [{name}] DONE acc={res['final_test_acc']} params={nparam:,} passes={res['group_passes']} in {res['train_seconds']}s\n", flush=True)
    return res

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", type=int, default=2)
    ap.add_argument("--mode", choices=["flat", "nested"], default="nested")
    ap.add_argument("--mod", type=int, default=307)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--train-n", type=int, default=120_000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-3)
    a = ap.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    name = f"G{a.groups}_{a.mode}_p{a.mod}"
    # print schedule diagnostics
    s_flat, eff_flat = make_schedule(a.groups, "flat")
    s_nest, eff_nest = make_schedule(a.groups, "nested")
    print(f"groups={a.groups} ({a.groups*GROUP} layers)")
    print(f"  flat   schedule ({len(s_flat)} group passes), effective per group: {eff_flat}")
    print(f"  nested schedule ({len(s_nest)} group passes), effective per group: {eff_nest}")
    r = train_eval(name, a.groups, a.mode, a.mod, a.train_n, 10_000, a.steps, a.batch, a.lr, device)
    out = os.path.join(HERE, f"results_nested_{name}.json")
    json.dump(r, open(out, "w"), indent=2)
    print(json.dumps({k: r[k] for k in ("variant","params","group_passes","effective_passes_per_group","final_test_acc","best_test_acc")}, indent=2))

if __name__ == "__main__":
    main()
