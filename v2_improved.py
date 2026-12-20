"""
v2 — improved nested-loop transformer. Two fixes for the "looping hurts convergence" problem:
  1) PASS EMBEDDING (cf. Universal Transformer step embeddings): a learned vector for each
     position in the loop schedule is added to the hidden state, so the network knows
     WHICH pass of the loop it is on instead of being a blind fixed-point iteration.
  2) REZERO-GATED RESIDUALS (cf. ReZero / Fixup): every residual branch gets a learnable
     scalar gate initialised to ~0, so the repeated stack starts near identity and cannot
     compound/distort the residual stream; gates grow only where useful.
Optional: 3) LOOP CURRICULUM — start with 1 pass per group, ramp to full schedule over
     the first --cur-frac of training.

Usage: python v2_improved.py --groups 2 --mode nested [--no-pass-emb] [--gate-init 0.0] [--cur-frac 0.3]
"""
import argparse, json, os, time
import torch
import torch.nn as nn
import torch.nn.functional as F
import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
def _load(n, f):
    spec = importlib.util.spec_from_file_location(n, os.path.join(HERE, f))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
lt = _load("lt", "looped_transformer.py")
nl = _load("nl", "nested_loop.py")
make_split, has_carry, GROUP = lt.make_split, lt.has_carry, nl.GROUP

class GBlock(nn.Module):
    """pre-LN block with ReZero-style learnable residual gates."""
    def __init__(self, d, heads, dropout, gate_init):
        super().__init__()
        self.ln1 = nn.LayerNorm(d); self.ln2 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(d, 4*d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4*d, d))
        self.g1 = nn.Parameter(torch.tensor(float(gate_init)))
        self.g2 = nn.Parameter(torch.tensor(float(gate_init)))
    def forward(self, x):
        h = self.ln1(x)
        x = x + self.g1 * self.attn(h, h, h, need_weights=False)[0]
        x = x + self.g2 * self.ffn(self.ln2(x))
        return x

class V2Net(nn.Module):
    def __init__(self, d=128, heads=4, G=2, mode="nested", vocab=308, seq_len=3,
                 dropout=0.1, pass_emb=True, gate_init=0.0):
        super().__init__()
        self.groups = nn.ModuleList([nn.ModuleList([GBlock(d, heads, dropout, gate_init)
                                     for _ in range(GROUP)]) for _ in range(G)])
        sched, self.eff = nl.make_schedule(G, mode)
        self.register_buffer("sched", torch.tensor(sched))
        self.pass_emb = nn.Embedding(len(sched), d) if pass_emb else None
        self.n_passes = len(sched)
        self.tok_emb = nn.Embedding(vocab, d)
        self.pos_emb = nn.Embedding(seq_len, d)
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)
        self.apply(self._init)
        if self.pass_emb is not None:
            nn.init.normal_(self.pass_emb.weight, std=0.02)
    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02); nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding) and m.weight is not None and m is not getattr(m, "_skip", None):
            nn.init.normal_(m.weight, std=0.02)
    def schedule_for(self, frac):
        """curriculum: use only the first `frac` of the schedule (>=1 pass per group)."""
        if frac >= 1.0:
            return self.sched.tolist()
        n = max(1, int(round(len(self.sched) * frac)))
        s = self.sched[:n].tolist()
        # ensure every group appears at least once
        for g in range(self.groups.__len__()):
            if g not in s:
                s.append(g)
        return s
    def forward(self, x, frac=1.0):
        h = self.tok_emb(x) + self.pos_emb(torch.arange(x.size(1), device=x.device))
        sched = self.schedule_for(frac) if frac < 1.0 else self.sched.tolist()
        # map used positions back to their schedule index for pass embeddings
        for pos, gi in enumerate(sched):
            if self.pass_emb is not None:
                # index = original position of this pass in the full schedule (approx: running pos)
                h = h + self.pass_emb.weight[pos % self.n_passes]
            for blk in self.groups[gi]:
                h = blk(h)
        return self.head(self.ln_f(h))

def train_eval(name, G, mode, P, n_train, n_test, steps, batch, lr, device,
               pass_emb=True, gate_init=0.0, cur_frac=0.0, seed=0):
    torch.manual_seed(seed)
    lt.P = P; lt.OP_TOKEN = P; lt.NUM_TOKENS = P
    vocab = P + 1
    train = make_split(n_train, 1); test = make_split(n_test, 2)
    model = V2Net(G=G, mode=mode, vocab=vocab, pass_emb=pass_emb, gate_init=gate_init).to(device)
    nparam = sum(p.numel() for p in model.parameters())
    x, s = train; xt, st = test
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    hist = []; best = 0.0; t0 = time.time()
    model.train()
    for step in range(1, steps + 1):
        frac = 1.0
        if cur_frac > 0:
            frac = min(1.0, step / (cur_frac * steps))
        idx = torch.randint(0, x.size(0), (batch,))
        xb = x[idx].to(device)
        loss = F.cross_entropy(model(xb, frac=frac)[:, -1], s[idx].to(device))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 500 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                acc = (model(xt.to(device))[:, -1].argmax(-1) == st.to(device)).float().mean().item()
            model.train(); best = max(best, acc)
            hist.append({"step": step, "loss": round(loss.item(), 4), "test_acc": round(acc, 4)})
            print(f"  [{name}] step {step:6d}/{steps}  loss {loss.item():.4f}  acc {acc:.4f}  ({time.time()-t0:.0f}s)", flush=True)
    model.eval()
    with torch.no_grad():
        pred = model(xt.to(device))[:, -1].argmax(-1).cpu()
        a, b = xt[:, 0], xt[:, 2]
        carry = has_carry(a, b)
    res = {"variant": name, "G": G, "mode": mode, "P": P, "params": nparam,
           "pass_emb": pass_emb, "gate_init": gate_init, "cur_frac": cur_frac,
           "final_test_acc": round((pred == st).float().mean().item(), 4), "best_test_acc": round(best, 4),
           "acc_with_carry": round((pred[carry] == st[carry]).float().mean().item(), 4),
           "acc_no_carry": round((pred[~carry] == st[~carry]).float().mean().item(), 4),
           "train_seconds": round(time.time() - t0), "history": hist}
    torch.save(model.state_dict(), os.path.join(HERE, f"ckpt_{name}.pt"))
    print(f"  [{name}] DONE acc={res['final_test_acc']} best={res['best_test_acc']} params={nparam:,} in {res['train_seconds']}s\n", flush=True)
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
    ap.add_argument("--no-pass-emb", action="store_true")
    ap.add_argument("--gate-init", type=float, default=0.0)
    ap.add_argument("--cur-frac", type=float, default=0.0)
    a = ap.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    tag = f"v2_G{a.groups}_{a.mode}_p{a.mod}" + ("_nopass" if a.no_pass_emb else "") + (f"_cur{int(a.cur_frac*100)}" if a.cur_frac else "")
    r = train_eval(tag, a.groups, a.mode, a.mod, a.train_n, 10_000, a.steps, a.batch, a.lr, dev,
                   pass_emb=not a.no_pass_emb, gate_init=a.gate_init, cur_frac=a.cur_frac)
    json.dump(r, open(os.path.join(HERE, f"results_{tag}.json"), "w"), indent=2)

if __name__ == "__main__":
    main()
