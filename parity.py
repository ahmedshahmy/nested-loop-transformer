"""Exp 8 — second task: PARITY of a binary string (state-tracking flavour).
Input: N=10 random bits; target: parity (sum mod 2) predicted at the last position.
Models: v2 nested-loop G2 vs plain 5-layer transformer. Also OOD length test (N=16)."""
import argparse, json, os, time
import torch, torch.nn as nn, torch.nn.functional as F
import importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
def _load(n, f):
    spec = importlib.util.spec_from_file_location(n, os.path.join(HERE, f))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
lt = _load("lt", "looped_transformer.py")
v2m = _load("v2", "v2_improved.py")
Block = lt.Block

N_TRAIN_LEN, POS_LEN, VOCAB = 10, 16, 2

class PlainNet(nn.Module):
    def __init__(self, d=128, heads=4, depth=5, dropout=0.1):
        super().__init__()
        self.blocks = nn.ModuleList([Block(d, heads, dropout) for _ in range(depth)])
        self.tok = nn.Embedding(VOCAB, d); self.pos = nn.Embedding(POS_LEN, d)
        self.ln = nn.LayerNorm(d); self.head = nn.Linear(d, VOCAB)
        self.apply(self._init)
    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear): nn.init.normal_(m.weight, std=0.02); nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding): nn.init.normal_(m.weight, std=0.02)
    def forward(self, x):
        h = self.tok(x) + self.pos(torch.arange(x.size(1), device=x.device))
        for b in self.blocks: h = b(h)
        return self.head(self.ln(h))

def make_parity(n, length, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 2, (n, length), generator=g)
    y = x.sum(1) % 2
    return x, y

def run(name, build, device, steps=6000, batch=512, lr=3e-3, seed=0):
    torch.manual_seed(seed)
    model = build().to(device)
    nparam = sum(p.numel() for p in model.parameters())
    xt, yt = make_parity(50_000, N_TRAIN_LEN, 1)
    xe, ye = make_parity(10_000, N_TRAIN_LEN, 2)          # eval same length
    xo, yo = make_parity(20_000, POS_LEN, 3)               # OOD length 16
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    t0 = time.time(); model.train()
    for step in range(1, steps + 1):
        i = torch.randint(0, xt.size(0), (batch,))
        xb = xt[i].to(device)
        loss = F.cross_entropy(model(xb)[:, -1], yt[i].to(device))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sch.step()
        if step % 1000 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                ae = (model(xe.to(device))[:, -1].argmax(-1).cpu() == ye).float().mean().item()
                ao = (model(xo.to(device))[:, -1].argmax(-1).cpu() == yo).float().mean().item()
            model.train()
            print(f"  [{name}] step {step:5d}/{steps} loss {loss.item():.4f} evalN10 {ae:.4f} OOD_N16 {ao:.4f} ({time.time()-t0:.0f}s)", flush=True)
    res = {"variant": name, "params": nparam, "eval_len10": round(ae, 4), "ood_len16": round(ao, 4),
           "train_seconds": round(time.time() - t0)}
    torch.save(model.state_dict(), os.path.join(HERE, f"ckpt_parity_{name}.pt"))
    print(f"  [{name}] DONE {res}\n", flush=True)
    return res

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--steps", type=int, default=6000); a = ap.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    res = {}
    res["plain5"] = run("plain5", lambda: PlainNet(), dev, steps=a.steps)
    res["v2G2nested"] = run("v2G2nested", lambda: v2m.V2Net(d=128, heads=4, G=2, mode="nested",
                          vocab=VOCAB, seq_len=POS_LEN), dev, steps=a.steps)
    json.dump(res, open(os.path.join(HERE, "results_parity.json"), "w"), indent=2)
    print(json.dumps(res, indent=2))

if __name__ == "__main__":
    main()
