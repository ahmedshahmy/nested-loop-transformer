"""
Looped Transformer — built from Ahamed's sketch:
  * A 5-layer transformer stack
  * A recurrent "loop x2" applied around the stack (each pass = weight-tied reuse of the same 5 layers)

Experiment: modular addition (a + b mod 101) — a classic diagnostic task that
stresses exactly the composition/recursion ability that looping targets.

Variants trained & compared (same data, same optimizer budget):
  A) baseline      : 5 layers, single pass           (reference)
  B) loop-tied     : 5 layers, passed TWICE, weights shared  (the sketch: loop x2)
  C) loop-untied   : 5 layers x2 passes with SEPARATE weights (10 layers) — depth control

Usage: python looped_transformer.py [--quick]
"""
import argparse, json, math, os, time, random
import torch
import torch.nn as nn
import torch.nn.functional as F

P = 101            # modulus
NUM_TOKENS = P     # tokens 0..100
OP_TOKEN = P       # token id for '+'  (vocab size = 102)
SEQ_LEN = 3        # [a, +, b]

# ---------------- data ----------------
def make_split(n, seed):
    g = torch.Generator().manual_seed(seed)
    a = torch.randint(0, P, (n,), generator=g)
    b = torch.randint(0, P, (n,), generator=g)
    s = (a + b) % P
    x = torch.stack([a, torch.full_like(a, OP_TOKEN), b], dim=1)  # (n,3)
    return x, s

def has_carry(a, b):
    ones  = ((a % 10) + (b % 10)) >= 10
    tens  = (((a // 10) % 10) + ((b // 10) % 10) + ((a % 10) + (b % 10)) // 10) >= 10
    return ones | tens

# ---------------- model ----------------
class Block(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(d); self.ln2 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(d, 4*d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4*d, d))
    def forward(self, x):
        h = self.ln1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        x = x + self.ffn(self.ln2(x))
        return x

class LoopedTransformer(nn.Module):
    """5-layer stack; `n_loops` passes over the stack.
       tie=True  -> weights shared across passes (true 'loop x2')
       tie=False -> fresh weights per pass (depth control)"""
    def __init__(self, d=128, heads=4, depth=5, n_loops=2, tie=True, dropout=0.1):
        super().__init__()
        self.depth, self.n_loops, self.tie = depth, n_loops, tie
        n_stacks = 1 if tie else n_loops
        self.stacks = nn.ModuleList([nn.ModuleList([Block(d, heads, dropout) for _ in range(depth)])
                                     for _ in range(n_stacks)])
        self.tok_emb = nn.Embedding(OP_TOKEN + 1, d)
        self.pos_emb = nn.Embedding(SEQ_LEN, d)
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, OP_TOKEN + 1)
        self.apply(self._init)
    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02); nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)
    def forward(self, x):
        h = self.tok_emb(x) + self.pos_emb(torch.arange(x.size(1), device=x.device))
        for stack in self.stacks:
            for _ in range(self.n_loops):          # the LOOP
                for blk in stack:
                    h = blk(h)
        return self.head(self.ln_f(h))

# ---------------- train ----------------
def run_variant(name, cfg, train, test, device, steps, batch, lr, log):
    model = LoopedTransformer(**cfg).to(device)
    nparam = sum(p.numel() for p in model.parameters())
    x, s = train
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    xt, st = test
    best, hist = 0.0, []
    t0 = time.time()
    model.train()
    for step in range(1, steps + 1):
        idx = torch.randint(0, x.size(0), (batch,))
        xb = x[idx].to(device)
        logits = model(xb)[:, -1]                       # predict next token after 'b'
        # teacher forcing style: target = sum, fed as the 4th token prediction
        loss = F.cross_entropy(logits, s[idx].to(device))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 500 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                acc = (model(xt.to(device))[:, -1].argmax(-1) == st.to(device)).float().mean().item()
                l = F.cross_entropy(model(xb)[:, -1], s[idx].to(device)).item()
            model.train()
            best = max(best, acc)
            hist.append({"step": step, "loss": round(l, 4), "test_acc": round(acc, 4)})
            print(f"  [{name}] step {step:6d}/{steps}  loss {l:.4f}  test_acc {acc:.4f}  ({time.time()-t0:.0f}s)", flush=True)
            log.write(json.dumps(hist[-1] | {"variant": name}) + "\n"); log.flush()
    # final analysis: overall + carry/no-carry breakdown, length-generalization n/a (fixed len 3)
    model.eval()
    with torch.no_grad():
        pred = model(xt.to(device))[:, -1].argmax(-1).cpu()
        a, b = xt[:, 0], xt[:, 2]
        carry = has_carry(a, b)
        acc_all  = (pred == st).float().mean().item()
        acc_carry = (pred[carry] == st[carry]).float().mean().item() if carry.any() else float("nan")
        acc_nocarry = (pred[~carry] == st[~carry]).float().mean().item()
    torch.save(model.state_dict(), os.path.join(os.path.dirname(os.path.abspath(__file__)), f"ckpt_{name}.pt"))
    res = {"variant": name, "cfg": cfg, "params": nparam, "final_test_acc": round(acc_all, 4),
           "best_test_acc": round(best, 4), "acc_with_carry": round(acc_carry, 4),
           "acc_no_carry": round(acc_nocarry, 4), "train_seconds": round(time.time() - t0), "history": hist}
    print(f"  [{name}] DONE acc={acc_all:.4f} (carry {acc_carry:.4f} / no-carry {acc_nocarry:.4f}) params={nparam:,} in {time.time()-t0:.0f}s\n", flush=True)
    return res

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    out = os.path.dirname(os.path.abspath(__file__))
    steps, batch, lr = (4000, 512, 3e-3) if args.quick else (15000, 512, 3e-3)
    torch.manual_seed(0); random.seed(0)
    train = make_split(50_000, 1)
    test  = make_split(10_000, 2)
    base = dict(d=128, heads=4, depth=5, dropout=0.1)
    variants = {
        "A_baseline_5layer":  {**base, "n_loops": 1, "tie": True},
        "B_loop_x2_tied":     {**base, "n_loops": 2, "tie": True},
        "C_loop_x2_untied":   {**base, "n_loops": 2, "tie": False},
    }
    results = {}
    with open(os.path.join(out, "train_log.jsonl"), "w") as log:
        for name, cfg in variants.items():
            r = run_variant(name, cfg, train, test, device, steps, batch, lr, log)
            results[name] = r
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps({k: {"acc": v["final_test_acc"], "params": v["params"],
                          "carry": v["acc_with_carry"], "no_carry": v["acc_no_carry"]}
                      for k, v in results.items()}, indent=2))

if __name__ == "__main__":
    main()
