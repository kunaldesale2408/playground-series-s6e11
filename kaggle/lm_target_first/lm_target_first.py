"""S6E11: our own target-first language model, compact row format (Kaggle GPU script kernel).

The generator (GReaT-style GPT-2) wrote the label first, then the columns in random order, each value as GPT-2 tokens.
This model learns the same thing: GPT-2 small reads [BOS, LABEL, COL_a, value tokens, COL_b, value tokens, ...] with
the columns in a fresh random order each time, and learns to predict every value token (and the end of each value).
A row x is then scored under both labels and K column orders, and Bayes' rule gives
    log-odds(x) = logsumexp_k log p(x | y=1, order_k) - logsumexp_k log p(x | y=0, order_k) + log prior odds.
Compact format: one learned token per column replaces "column_name is"; values keep their exact GPT-2 tokens; an END
target closes each value; the softmax covers only the value tokens that occur in the data (plus END). BOS, LABEL and
column tokens are inputs only, never targets (their order is our own shuffle).

Parallelism: one worker process per GPU, folds split across GPUs; every finished fold is saved at once.
Outputs (OUT_DIR, default /kaggle/working):
  fold{k}_idx.npy (int32 held-out rows), fold{k}_oof.npy / fold{k}_test.npy (float32 log-odds),
  fold{k}_oof_ll.npy / fold{k}_test_ll.npy (float16 log-likelihoods [n, K, 2]: order x label),
  folds.npy, and once all 5 folds exist: oof.npy, test.npy (mean of fold models), fold_ids.npy, manifest.json.
Env: FOLDS=0,1,2,3,4  EPOCHS=2  LR=1e-4  LR_NEW=1e-3  BS=128  K_OOF=10  K_TEST=8  MODEL=openai-community/gpt2
     TIME_BUDGET_H=11.3  BENCH=<steps> (fold 0 only: timing + a rough AUC)  SMOKE=1 (tiny random model, CPU)
     DATA_DIR  OUT_DIR
"""
import glob
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

T0 = time.time()
ENV = os.environ.get
SMOKE = ENV("SMOKE", "0") == "1"
CFG = dict(
    model=ENV("MODEL", "tiny" if SMOKE else "openai-community/gpt2"),
    folds=[int(f) for f in ENV("FOLDS", "3,4").split(",")],
    epochs=float(ENV("EPOCHS", "4")),
    lr=float(ENV("LR", "1e-4")),
    lr_new=float(ENV("LR_NEW", "1e-3")),
    bs=int(ENV("BS", "128")),
    eval_bs=int(ENV("EVAL_BS", "1024")),
    k_oof=int(ENV("K_OOF", "6")),
    k_test=int(ENV("K_TEST", "3")),
    warmup=0.02,
    bench=int(ENV("BENCH", "0")),
    time_budget_h=float(ENV("TIME_BUDGET_H", "11.3")),
    seed=42,
    smoke=SMOKE,
)
TARGET = "is_fraud"
TAG = f"[gpu {ENV('GPU_TAG', '-')}]"


def log(*a):
    print(f"[{(time.time() - T0) / 60:7.1f} min] {TAG}", *a, flush=True)


def find_data():
    if ENV("DATA_DIR"):
        return ENV("DATA_DIR")
    hits = [p for p in glob.glob("/kaggle/input/**/train.csv", recursive=True) if "s6e11" in p]
    assert hits, "competition train.csv not found under /kaggle/input (attach playground-series-s6e11)"
    return os.path.dirname(hits[0])


# ------------------------------------------------------------------ data
class Rows:
    """Every row as column value codes; builds token sequences for any batch, label and column order."""

    def __init__(self, d):
        from transformers import GPT2TokenizerFast
        tok = GPT2TokenizerFast.from_pretrained("openai-community/gpt2")
        tr = pd.read_csv(os.path.join(d, "train.csv"), dtype=str, keep_default_na=False)
        te = pd.read_csv(os.path.join(d, "test.csv"), dtype=str, keep_default_na=False)
        if SMOKE:
            yy = tr[TARGET].astype(float).astype(int).values
            keep = np.sort(np.concatenate([np.where(yy == 1)[0][:300], np.where(yy == 0)[0][:2700]]))
            self.keep = keep
            tr, te = tr.iloc[keep].reset_index(drop=True), te.iloc[:1000].reset_index(drop=True)
        self.y = tr[TARGET].astype(float).astype(int).values  # written as "0.0" / "1.0"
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
        self.EOV = len(self.used)                       # END target index
        self.nc = len(self.cols)
        self.Lc = max(M.shape[1] for M in self.tokm)
        self.BOS, self.LAB0, self.COL0 = self.V, self.V + 1, self.V + 3
        self.n_spec = 3 + self.nc
        tl = 2 + sum(1 + self.lens[c][self.codes[:, c]] for c in range(self.nc))
        log(f"{len(self.cols)} columns, {len(self.used)} value tokens, sequence length mean {tl.mean():.1f} max {tl.max()}")

    def build(self, rows, labels, rs):
        """rows: indices into train+test (test rows follow train rows). Returns ids, targets, mask (numpy)."""
        B, nc, Lc = len(rows), self.nc, self.Lc
        perm = np.argsort(rs.rand(B, nc), 1)            # perm[r, j] = column written at slot j
        slot = np.argsort(perm, 1)                       # slot of column c
        T = np.zeros((B, nc, Lc), np.int64)
        Ln = np.zeros((B, nc), np.int64)
        ar = np.arange(B)
        for c in range(nc):
            v = self.codes[rows, c]
            t = self.tokm[c][v]
            T[ar, slot[:, c], :t.shape[1]] = t
            Ln[ar, slot[:, c]] = self.lens[c][v]
        seg = 1 + Ln
        start = 2 + np.cumsum(seg, 1) - seg              # position of each slot's column token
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
        tgt[r, s] = OUT[Tf[:, 0]]                        # column token predicts the first value token
        for t in range(Lc):
            m = t < Lf
            ids[r[m], s[m] + 1 + t] = Tf[m, t]
            nxt = np.where(t + 1 < Lf, OUT[Tf[:, min(t + 1, Lc - 1)]], self.EOV)
            tgt[r[m], s[m] + 1 + t] = nxt[m]             # value token predicts the next one, or END
        mask = np.arange(Lmax)[None, :] < total[:, None]
        return ids, tgt, mask


# ------------------------------------------------------------------ model
class LM(nn.Module):
    def __init__(self, name, R):
        super().__init__()
        from transformers import GPT2Config, GPT2Model
        if name == "tiny":
            self.body = GPT2Model(GPT2Config(n_layer=2, n_head=2, n_embd=64))
        else:
            try:  # PyTorch SDPA attention: faster on T4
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
def score(model, R, rows, K, dev, seed, amp):
    """Log-likelihood of each row under label 0 / 1 for K column orders (the same order for both labels)."""
    model.eval()
    out = np.zeros((len(rows), K, 2), np.float32)
    rs = np.random.RandomState(seed)
    for k in range(K):
        for s0 in range(0, len(rows), CFG["eval_bs"]):
            b = rows[s0:s0 + CFG["eval_bs"]]
            pseed = rs.randint(2 ** 31 - 1)
            for lab in (0, 1):
                ids, tgt, mask = R.build(b, np.full(len(b), lab), np.random.RandomState(pseed))
                ids, tgt, mask = to_dev(ids, tgt, mask, dev)
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    lp, sel = model.token_logp(ids, mask, tgt)
                rowsum = torch.zeros(len(b), device=dev).index_add_(0, sel.nonzero()[:, 0], lp.float())
                out[s0:s0 + len(b), k, lab] = rowsum.cpu().numpy()
    model.train()
    return out


def log_odds(ll, prior):
    lse = lambda a: a.max(1) + np.log(np.exp(a - a.max(1, keepdims=True)).sum(1))  # noqa: E731
    return (lse(ll[:, :, 1].astype(np.float64)) - lse(ll[:, :, 0].astype(np.float64))
            + math.log(prior / (1 - prior))).astype(np.float32)


def train(model, R, rows, dev, rs, amp, name, mon=None):
    bs = CFG["bs"]
    per = math.ceil(len(rows) / bs)
    total = CFG["bench"] if CFG["bench"] else max(1, int(per * CFG["epochs"]))
    new = set(id(p) for p in model.new_params())
    groups = [{"params": [p for p in model.parameters() if id(p) not in new], "lr": CFG["lr"]},
              {"params": model.new_params(), "lr": CFG["lr_new"]}]
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    base = [g["lr"] for g in groups]
    warm = max(1, int(total * CFG["warmup"]))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    yt = R.y
    step, t0, run = 0, time.time(), None
    log(f"{name}: {len(rows):,} rows, {total:,} steps of {bs}")
    while step < total:
        order = rs.permutation(rows)
        for s0 in range(0, len(order), bs):
            b = order[s0:s0 + bs]
            ids, tgt, mask = to_dev(*R.build(b, yt[b], rs), dev)
            f = min((step + 1) / warm, max(0.0, (total - step) / max(1, total - warm)))
            for g, lr in zip(groups, base):
                g["lr"] = lr * f
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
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
            if step % 500 == 0 or step == total or (SMOKE and step % 20 == 0):
                rate = step * bs / (time.time() - t0)
                log(f"{name} step {step:,}/{total:,} loss/token {run:.4f}  {rate:,.0f} rows/s, "
                    f"train ETA {(total - step) * bs / rate / 60:.0f} min")
            if mon is not None and (step % per == 0 or step == total):
                ll = score(model, R, mon, 2, dev, 7, amp)
                log(f"{name} epoch {step / per:.2f}: monitor AUC (2 orders, {len(mon):,} rows) "
                    f"{roc_auc_score(R.y[mon], log_odds(ll, 0.5)):.5f}")
            if step >= total:
                break
    return step * bs / (time.time() - t0)


# ------------------------------------------------------------------ folds
def run_fold(k, R, folds, dev, out_dir, amp):
    torch.manual_seed(CFG["seed"] + k)
    rs = np.random.RandomState(CFG["seed"] + k)
    tr, va = np.where(folds != k)[0], np.where(folds == k)[0]
    model = LM(CFG["model"], R).to(dev)
    mon = rs.choice(va, size=min(20000, len(va)), replace=False)
    t0 = time.time()
    rate = train(model, R, tr, dev, rs, amp, f"fold {k}", mon)
    t1 = time.time()
    if CFG["bench"]:
        ll = score(model, R, mon[:5000], 2, dev, 11, amp)
        srate = 5000 * 2 * 2 / (time.time() - t1)
        auc = roc_auc_score(R.y[mon[:5000]], log_odds(ll, 0.5))
        per_fold = (len(tr) * CFG["epochs"] / rate + len(va) * CFG["k_oof"] * 2 / srate
                    + R.n_te * CFG["k_test"] * 2 / srate) / 60
        log(f"BENCH: train {rate:,.0f} rows/s, score {srate:,.0f} sequences/s, rough AUC after {CFG['bench']} steps "
            f"{auc:.4f}. Full fold at EPOCHS={CFG['epochs']}, K_OOF={CFG['k_oof']}, K_TEST={CFG['k_test']}: "
            f"~{per_fold:.0f} min per GPU")
        return
    prior = R.y[tr].mean()
    oof_ll = score(model, R, va, CFG["k_oof"], dev, 1000 + k, amp)
    t2 = time.time()
    test_ll = score(model, R, R.n_tr + np.arange(R.n_te), CFG["k_test"], dev, 2000 + k, amp)
    oof = log_odds(oof_ll, prior)
    np.save(os.path.join(out_dir, f"fold{k}_oof_ll.npy"), oof_ll.astype(np.float16))
    np.save(os.path.join(out_dir, f"fold{k}_test_ll.npy"), test_ll.astype(np.float16))
    np.save(os.path.join(out_dir, f"fold{k}_test.npy"), log_odds(test_ll, prior))
    np.save(os.path.join(out_dir, f"fold{k}_idx.npy"), va.astype(np.int32))
    np.save(os.path.join(out_dir, f"fold{k}_oof.npy"), oof)   # written last: marks the fold as done
    one = roc_auc_score(R.y[va], oof_ll[:, 0, 1] - oof_ll[:, 0, 0])
    log(f"fold {k} AUC {roc_auc_score(R.y[va], oof):.5f} ({CFG['k_oof']} orders; one order {one:.5f})  "
        f"train {(t1 - t0) / 60:.0f} min, score OOF {(t2 - t1) / 60:.0f} min, test {(time.time() - t2) / 60:.0f} min")
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()


def worker(out_dir):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"
    R = Rows(find_data())
    folds = np.load(os.path.join(out_dir, "folds.npy"))
    if SMOKE:
        folds = folds[R.keep]
    budget, last = CFG["time_budget_h"] * 3600, None
    for k in (CFG["folds"][:1] if CFG["bench"] else CFG["folds"]):
        if os.path.exists(os.path.join(out_dir, f"fold{k}_oof.npy")):
            log(f"fold {k} already done, skipping")
            continue
        if last is not None and time.time() - T0 + 1.1 * last > budget:
            log(f"time guard: stopping before fold {k} (a fold takes ~{last / 3600:.1f} h)")
            break
        t = time.time()
        run_fold(k, R, folds, dev, out_dir, amp)
        last = time.time() - t


def assemble(out_dir, y, folds, n_te):
    if not all(os.path.exists(os.path.join(out_dir, f"fold{k}_oof.npy")) for k in range(5)):
        log("not all folds done yet: no oof.npy; rerun with FOLDS=<missing> and merge locally")
        return
    oof, test, fa = np.zeros(len(y), np.float32), np.zeros(n_te), []
    for k in range(5):
        idx = np.load(os.path.join(out_dir, f"fold{k}_idx.npy"))
        oof[idx] = np.load(os.path.join(out_dir, f"fold{k}_oof.npy"))
        test += np.load(os.path.join(out_dir, f"fold{k}_test.npy")) / 5
        fa.append(round(float(roc_auc_score(y[idx], oof[idx])), 5))
    np.save(os.path.join(out_dir, "oof.npy"), oof)
    np.save(os.path.join(out_dir, "test.npy"), test.astype(np.float32))
    np.save(os.path.join(out_dir, "fold_ids.npy"), folds)
    man = {"name": "lm_target_first", "cv_auc": float(roc_auc_score(y, oof)), "fold_auc": fa,
           "prediction_scale": "logit", "split": "StratifiedKFold(5, shuffle=True, random_state=42)", "cfg": CFG,
           "minutes": round((time.time() - T0) / 60, 1)}
    json.dump(man, open(os.path.join(out_dir, "manifest.json"), "w"), indent=1)
    log(f"assembled: CV AUC {man['cv_auc']:.5f} folds {fa}")


def main():
    out_dir = ENV("OUT_DIR", "/kaggle/working")
    os.makedirs(out_dir, exist_ok=True)
    if ENV("WORKER") == "1":
        worker(out_dir)
        return
    log("cfg", CFG)
    d = find_data()
    y = pd.read_csv(os.path.join(d, "train.csv"), usecols=[TARGET])[TARGET].astype(float).astype(int).values
    folds = np.zeros(len(y), np.int8)
    for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)):
        folds[va] = k
    np.save(os.path.join(out_dir, "folds.npy"), folds)
    n_gpu = torch.cuda.device_count()
    todo = CFG["folds"][:1] if CFG["bench"] else CFG["folds"]
    if n_gpu < 2 and len(todo) > 1:  # one GPU: folds would run back to back, doubling the GPU hours
        log(f"only {n_gpu} GPU: running fold {todo[0]} alone (asked for {todo})")
        todo = todo[:1]
        os.environ["FOLDS"] = str(todo[0])
        CFG["folds"] = todo
    if n_gpu >= 2 and len(todo) > 1:
        procs = []
        for g in range(n_gpu):
            mine = todo[g::n_gpu]
            if mine:
                env = dict(os.environ, WORKER="1", CUDA_VISIBLE_DEVICES=str(g), GPU_TAG=str(g),
                           FOLDS=",".join(map(str, mine)))
                procs.append(subprocess.Popen([sys.executable, os.path.abspath(__file__)], env=env))
                log(f"started worker on GPU {g} for folds {mine}")
        codes = [p.wait() for p in procs]
        log("workers finished with exit codes", codes)
    else:
        os.environ["WORKER"] = "1"
        worker(out_dir)
    if not CFG["bench"] and not SMOKE:
        te_n = len(pd.read_csv(os.path.join(d, "test.csv"), usecols=["id"]))
        assemble(out_dir, y, folds, te_n)
    log("done")


if __name__ == "__main__":
    main()
