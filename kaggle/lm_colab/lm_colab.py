"""S6E11 target-first LM, Colab version: one GPU, resumable after a disconnect.

Same model and row format as kaggle/lm_target_first/lm_target_first.py (see its docstring). Differences:
  * training is deterministic per step (epoch order from seed+fold+epoch, column orders from seed+fold+step), so a
    checkpoint (model, optimizer, scaler, step) every CKPT_MIN minutes is enough to resume exactly;
  * scoring saves every column order as it finishes (fold{k}_{oof,test}_ll_o{j}.npy) and skips finished ones;
  * a monitor AUC (20k held-out rows, 2 orders) after every epoch goes to fold{k}_monitor.csv: the learning curve;
  * GPT-2 attention via PyTorch SDPA when available.
Outputs in OUT_DIR, same names as the Kaggle kernel: fold{k}_idx.npy, fold{k}_oof.npy, fold{k}_test.npy (log-odds),
fold{k}_oof_ll.npy, fold{k}_test_ll.npy; fold{k}_oof.npy is written last and marks the fold as done.
Env: FOLDS=0  EPOCHS=4  LR=1e-4  LR_NEW=1e-3  BS=128  EVAL_BS=1024  K_OOF=6  K_TEST=3  CKPT_MIN=15  DATA_DIR  OUT_DIR
"""
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

T0 = time.time()
ENV = os.environ.get
CFG = dict(
    model=ENV("MODEL", "openai-community/gpt2"),
    folds=[int(f) for f in ENV("FOLDS", "0").split(",")],
    epochs=float(ENV("EPOCHS", "4")),
    lr=float(ENV("LR", "1e-4")),
    lr_new=float(ENV("LR_NEW", "1e-3")),
    bs=int(ENV("BS", "128")),
    eval_bs=int(ENV("EVAL_BS", "1024")),
    k_oof=int(ENV("K_OOF", "6")),
    k_test=int(ENV("K_TEST", "3")),
    ckpt_min=float(ENV("CKPT_MIN", "15")),
    warmup=0.02,
    seed=42,
)
TARGET = "is_fraud"


def log(*a):
    print(f"[{(time.time() - T0) / 60:7.1f} min]", *a, flush=True)


def rng(seed, k, step):
    """Column-order RNG for one training step: the same after a resume."""
    return np.random.RandomState((seed * 1_000_003 + k * 7_919 + step) % (2 ** 32))


# ------------------------------------------------------------------ data (identical to the Kaggle kernel)
class Rows:
    def __init__(self, d):
        from transformers import GPT2TokenizerFast
        tok = GPT2TokenizerFast.from_pretrained("openai-community/gpt2")
        tr = pd.read_csv(os.path.join(d, "train.csv"), dtype=str, keep_default_na=False)
        te = pd.read_csv(os.path.join(d, "test.csv"), dtype=str, keep_default_na=False)
        self.y = tr[TARGET].astype(float).astype(int).values
        self.cols = [c for c in tr.columns if c not in ("id", TARGET)]
        self.n_tr, self.n_te = len(tr), len(te)
        al = pd.concat([tr[self.cols], te[self.cols]], ignore_index=True)
        self.V = tok.vocab_size
        codes, self.tokm, self.lens, used = [], [], [], set()
        for c in self.cols:
            cd, uniq = pd.factorize(al[c])
            ids = tok([" " + u for u in uniq], add_special_tokens=False)["input_ids"]
            M = np.zeros((len(uniq), max(len(x) for x in ids)), np.int64)
            for i, x in enumerate(ids):
                M[i, :len(x)] = x
                used.update(x)
            codes.append(cd.astype(np.int32))
            self.tokm.append(M)
            self.lens.append(np.array([len(x) for x in ids], np.int64))
        self.codes = np.stack(codes, 1)
        self.used = np.array(sorted(used), np.int64)
        self.out_index = np.full(self.V, -1, np.int64)
        self.out_index[self.used] = np.arange(len(self.used))
        self.EOV = len(self.used)
        self.nc = len(self.cols)
        self.Lc = max(M.shape[1] for M in self.tokm)
        self.BOS, self.LAB0, self.COL0 = self.V, self.V + 1, self.V + 3
        self.n_spec = 3 + self.nc
        tl = 2 + sum(1 + self.lens[c][self.codes[:, c]] for c in range(self.nc))
        log(f"{len(self.cols)} columns, {len(self.used)} value tokens, sequence length mean {tl.mean():.1f} max {tl.max()}")

    def build(self, rows, labels, rs):
        B, nc, Lc = len(rows), self.nc, self.Lc
        perm = np.argsort(rs.rand(B, nc), 1)
        slot = np.argsort(perm, 1)
        T = np.zeros((B, nc, Lc), np.int64)
        Ln = np.zeros((B, nc), np.int64)
        ar = np.arange(B)
        for c in range(nc):
            v = self.codes[rows, c]
            t = self.tokm[c][v]
            T[ar, slot[:, c], :t.shape[1]] = t
            Ln[ar, slot[:, c]] = self.lens[c][v]
        seg = 1 + Ln
        start = 2 + np.cumsum(seg, 1) - seg
        total = 2 + seg.sum(1)
        Lmax = int(total.max())
        ids = np.zeros((B, Lmax), np.int64)
        tgt = np.full((B, Lmax), -100, np.int64)
        ids[:, 0] = self.BOS
        ids[:, 1] = self.LAB0 + labels
        r = np.repeat(ar, nc)
        s = start.ravel()
        Tf, Lf = T.reshape(B * nc, Lc), Ln.ravel()
        ids[r, s] = self.COL0 + perm.ravel()
        OUT = self.out_index
        tgt[r, s] = OUT[Tf[:, 0]]
        for t in range(Lc):
            m = t < Lf
            ids[r[m], s[m] + 1 + t] = Tf[m, t]
            nxt = np.where(t + 1 < Lf, OUT[Tf[:, min(t + 1, Lc - 1)]], self.EOV)
            tgt[r[m], s[m] + 1 + t] = nxt[m]
        mask = np.arange(Lmax)[None, :] < total[:, None]
        return ids, tgt, mask


# ------------------------------------------------------------------ model (identical, plus SDPA attention)
class LM(nn.Module):
    def __init__(self, name, R):
        super().__init__()
        from transformers import GPT2Model
        try:
            self.body = GPT2Model.from_pretrained(name, attn_implementation="sdpa")
        except (TypeError, ValueError, ImportError):
            self.body = GPT2Model.from_pretrained(name)
        d = self.body.config.n_embd
        wte = self.body.wte.weight.detach()
        self.V = R.V
        self.spec = nn.Embedding(R.n_spec, d)
        self.eov = nn.Parameter(wte.mean(0).clone())
        self.bias = nn.Parameter(torch.zeros(len(R.used) + 1))
        with torch.no_grad():
            self.spec.weight.copy_(wte.mean(0, keepdim=True) + 0.02 * torch.randn(R.n_spec, d))
        self.register_buffer("used", torch.as_tensor(R.used))

    def new_params(self):
        return [self.spec.weight, self.eov, self.bias]

    def token_logp(self, ids, mask, tgt):
        spec = ids >= self.V
        e = self.body.wte(ids.clamp(max=self.V - 1))
        e = torch.where(spec[..., None], self.spec((ids - self.V).clamp(min=0)).to(e.dtype), e)
        h = self.body(inputs_embeds=e, attention_mask=mask.long()).last_hidden_state
        sel = tgt >= 0
        W = torch.cat([self.body.wte.weight[self.used], self.eov[None]], 0)
        logits = (h[sel] @ W.t()).float() + self.bias
        lp = torch.log_softmax(logits, -1).gather(1, tgt[sel][:, None]).squeeze(1)
        return lp, sel


def to_dev(ids, tgt, mask, dev):
    return (torch.from_numpy(ids).to(dev, non_blocking=True), torch.from_numpy(tgt).to(dev, non_blocking=True),
            torch.from_numpy(mask).to(dev, non_blocking=True))


@torch.no_grad()
def score_order(model, R, rows, dev, pseed_rs):
    """Log-likelihood [n, 2] of rows under label 0 / 1 for one column order per batch."""
    model.eval()
    out = np.zeros((len(rows), 2), np.float32)
    for s0 in range(0, len(rows), CFG["eval_bs"]):
        b = rows[s0:s0 + CFG["eval_bs"]]
        pseed = pseed_rs.randint(2 ** 31 - 1)
        for lab in (0, 1):
            ids, tgt, mask = to_dev(*R.build(b, np.full(len(b), lab), np.random.RandomState(pseed)), dev)
            with torch.autocast("cuda", dtype=torch.float16):
                lp, sel = model.token_logp(ids, mask, tgt)
            rowsum = torch.zeros(len(b), device=dev).index_add_(0, sel.nonzero()[:, 0], lp.float())
            out[s0:s0 + len(b), lab] = rowsum.cpu().numpy()
    model.train()
    return out


def score(model, R, rows, K, dev, seed, out_dir=None, tag=None):
    """[n, K, 2]; with out_dir/tag each order is saved as it finishes and reused after a restart."""
    res = []
    for j in range(K):
        p = os.path.join(out_dir, f"{tag}_o{j}.npy") if out_dir else None
        if p and os.path.exists(p):
            res.append(np.load(p))
            continue
        t = time.time()
        ll = score_order(model, R, rows, dev, np.random.RandomState(seed * 1000 + j))
        if p:
            np.save(p + ".tmp.npy", ll)
            os.replace(p + ".tmp.npy", p)
            log(f"{tag}: order {j + 1}/{K} scored in {(time.time() - t) / 60:.1f} min")
        res.append(ll)
    return np.stack(res, 1)


def log_odds(ll, prior):
    lse = lambda a: a.max(1) + np.log(np.exp(a - a.max(1, keepdims=True)).sum(1))  # noqa: E731
    return (lse(ll[:, :, 1].astype(np.float64)) - lse(ll[:, :, 0].astype(np.float64))
            + math.log(prior / (1 - prior))).astype(np.float32)


def train(model, R, rows, dev, k, out_dir, mon):
    bs = CFG["bs"]
    per = math.ceil(len(rows) / bs)
    total = max(1, int(per * CFG["epochs"]))
    new = set(id(p) for p in model.new_params())
    groups = [{"params": [p for p in model.parameters() if id(p) not in new], "lr": CFG["lr"]},
              {"params": model.new_params(), "lr": CFG["lr_new"]}]
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    base = [g["lr"] for g in groups]
    warm = max(1, int(total * CFG["warmup"]))
    scaler = torch.amp.GradScaler("cuda")
    ck = os.path.join(out_dir, f"fold{k}_ckpt.pt")
    step = 0
    if os.path.exists(ck):
        st = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        scaler.load_state_dict(st["scaler"])
        torch.set_rng_state(st["rng_cpu"].cpu())  # dropout masks continue exactly where they stopped
        if dev.type == "cuda" and st.get("rng_cuda") is not None:
            torch.cuda.set_rng_state(st["rng_cuda"].cpu())
        step = st["step"]
        log(f"fold {k}: resumed from checkpoint at step {step:,}/{total:,} (epoch {step / per:.2f})")
        if st.get("done"):
            return
    else:
        log(f"fold {k}: {len(rows):,} training rows, {total:,} steps of {bs} ({CFG['epochs']} epochs)")

    def save(done=False):
        st = {"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "step": step,
              "done": done, "cfg": CFG, "rng_cpu": torch.get_rng_state(),
              "rng_cuda": torch.cuda.get_rng_state() if dev.type == "cuda" else None}
        torch.save(st, ck + ".tmp")
        os.replace(ck + ".tmp", ck)

    t0, s0, last_ck, run = time.time(), step, time.time(), None
    while step < total:
        e, pos = divmod(step, per)
        order = np.random.RandomState(CFG["seed"] * 1000 + 100 * k + e).permutation(rows)
        b = order[pos * bs:(pos + 1) * bs]
        ids, tgt, mask = to_dev(*R.build(b, R.y[b], rng(CFG["seed"], k, step)), dev)
        f = min((step + 1) / warm, max(0.0, (total - step) / max(1, total - warm)))
        for g, lr in zip(opt.param_groups, base):  # opt.param_groups: load_state_dict replaces the group dicts
            g["lr"] = lr * f
        with torch.autocast("cuda", dtype=torch.float16):
            lp, _ = model.token_logp(ids, mask, tgt)
            loss = -lp.mean()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        step += 1
        run = loss.item() if run is None else 0.98 * run + 0.02 * loss.item()
        if step % 500 == 0 or step == total:
            rate = (step - s0) * bs / (time.time() - t0)
            log(f"fold {k} step {step:,}/{total:,} (epoch {step / per:.2f}) loss/token {run:.4f}  {rate:,.0f} rows/s, "
                f"train ETA {(total - step) * bs / rate / 60:.0f} min")
        if step % per == 0 or step == total:
            ll = score(model, R, mon, 2, dev, 7)
            a = roc_auc_score(R.y[mon], log_odds(ll, 0.5))
            log(f"fold {k} epoch {step / per:.2f}: monitor AUC (2 orders, {len(mon):,} held-out rows) {a:.5f}")
            with open(os.path.join(out_dir, f"fold{k}_monitor.csv"), "a") as fh:
                fh.write(f"{step / per:.3f},{a:.6f},{run:.5f},{time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            save(done=step == total)
            last_ck = time.time()
            log(f"fold {k}: checkpoint saved (epoch end)")
        elif time.time() - last_ck > CFG["ckpt_min"] * 60:
            save()
            last_ck = time.time()
            log(f"fold {k}: checkpoint saved at step {step:,}")


def run_fold(k, R, folds, dev, out_dir):
    torch.manual_seed(CFG["seed"] + k)
    tr, va = np.where(folds != k)[0], np.where(folds == k)[0]
    mon = np.random.RandomState(CFG["seed"] + k).choice(va, size=min(20000, len(va)), replace=False)
    model = LM(CFG["model"], R).to(dev)
    t0 = time.time()
    train(model, R, tr, dev, k, out_dir, mon)
    t1 = time.time()
    prior = R.y[tr].mean()
    oof_ll = score(model, R, va, CFG["k_oof"], dev, 1000 + k, out_dir, f"fold{k}_oof_ll")
    t2 = time.time()
    test_ll = score(model, R, R.n_tr + np.arange(R.n_te), CFG["k_test"], dev, 2000 + k, out_dir, f"fold{k}_test_ll")
    oof = log_odds(oof_ll, prior)
    np.save(os.path.join(out_dir, f"fold{k}_oof_ll.npy"), oof_ll.astype(np.float16))
    np.save(os.path.join(out_dir, f"fold{k}_test_ll.npy"), test_ll.astype(np.float16))
    np.save(os.path.join(out_dir, f"fold{k}_test.npy"), log_odds(test_ll, prior))
    np.save(os.path.join(out_dir, f"fold{k}_idx.npy"), va.astype(np.int32))
    np.save(os.path.join(out_dir, f"fold{k}_oof.npy"), oof)  # written last: marks the fold as done
    one = roc_auc_score(R.y[va], oof_ll[:, 0, 1] - oof_ll[:, 0, 0])
    log(f"FOLD {k} DONE: AUC {roc_auc_score(R.y[va], oof):.5f} ({CFG['k_oof']} orders; one order {one:.5f}); "
        f"this session: train {(t1 - t0) / 60:.0f} min, score OOF {(t2 - t1) / 60:.0f} min, "
        f"test {(time.time() - t2) / 60:.0f} min")
    del model
    torch.cuda.empty_cache()


def main():
    out_dir, d = ENV("OUT_DIR"), ENV("DATA_DIR")
    assert out_dir and d, "set OUT_DIR and DATA_DIR"
    os.makedirs(out_dir, exist_ok=True)
    assert torch.cuda.is_available(), "no GPU: Runtime > Change runtime type > T4 GPU"
    dev = torch.device("cuda")
    log("cfg", CFG, "| GPU", torch.cuda.get_device_name(0))
    R = Rows(d)
    folds = np.zeros(R.n_tr, np.int8)
    for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(R.n_tr), R.y)):
        folds[va] = k
    np.save(os.path.join(out_dir, "folds.npy"), folds)
    for k in CFG["folds"]:
        if os.path.exists(os.path.join(out_dir, f"fold{k}_oof.npy")):
            log(f"fold {k} already done, skipping")
            continue
        run_fold(k, R, folds, dev, out_dir)
    log("done")


if __name__ == "__main__":
    main()
