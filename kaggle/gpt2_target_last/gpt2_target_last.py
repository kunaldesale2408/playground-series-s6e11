"""S6E11: GPT-2 "target-last" classifier, 5 folds on the community split (Kaggle GPU script kernel).

Each row is written as text from the raw CSV strings ("amount 1269.35, hours 3.2, ..."), so numbers are
tokenised exactly as the GReaT/GPT-2 generator wrote them. A pretrained GPT-2 reads the row and a linear head
on the LAST token predicts fraud. This differs from the public GPT-2 member (masayakawamata), which is a
generative target-FIRST model scored by Bayes' rule, so its errors should differ too.

Outputs (in /kaggle/working, or OUT_DIR):
  fold{k}_idx.npy   int32  validation row indices of fold k
  fold{k}_oof.npy   float32 validation logits (same order as fold{k}_idx)
  fold{k}_test.npy  float32 test logits of the fold-k model
  folds.npy         int8   fold id of every training row (checked against ours on import)
  oof.npy, test.npy, fold_ids.npy, manifest.json   once all 5 folds exist (logits; test = fold mean)
A time guard stops before a fold that would not finish inside TIME_BUDGET_H; rerun with FOLDS=... for the rest
and merge locally with src/merge_kernel_folds.py.

Env overrides: FOLDS="0,1,2,3,4"  EPOCHS=1  LR=5e-5  BS=64  NEG_FRAC=1.0  MODEL=openai-community/gpt2
               TIME_BUDGET_H=11.3  SMOKE=1 (tiny random model, 3k rows: CPU check)  DATA_DIR  OUT_DIR
"""
import glob
import json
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
SMOKE = os.environ.get("SMOKE", "0") == "1"
CFG = dict(
    model=os.environ.get("MODEL", "tiny" if SMOKE else "openai-community/gpt2"),
    tokenizer="openai-community/gpt2",
    folds=[int(f) for f in os.environ.get("FOLDS", "0,1,2,3,4").split(",")],
    epochs=float(os.environ.get("EPOCHS", "1")),
    lr=float(os.environ.get("LR", "5e-5")),
    bs=int(os.environ.get("BS", "64")),
    eval_bs=512,
    wd=0.01,
    warmup=0.03,
    neg_frac=float(os.environ.get("NEG_FRAC", "1.0")),
    time_budget_h=float(os.environ.get("TIME_BUDGET_H", "11.3")),
    seed=42,
    fold_seed=42,
    smoke=SMOKE,
)
TARGET = "is_fraud"
# one short word per column (fewer tokens = faster); values keep their exact CSV text
SHORT = {
    "amount_usd": "amount", "hours_since_last_txn": "hours", "txn_count_last_24h": "count",
    "distance_from_home_km": "distance", "card_age_months": "card", "customer_age": "age",
    "account_balance_usd": "balance", "cvv_retry_count": "cvv", "velocity_score": "velocity",
    "time_of_day_hour": "hour", "day_of_week": "day", "merchant_risk_score": "risk", "prior_disputes": "disputes",
    "merchant_category": "merchant", "card_type": "type", "auth_method": "auth", "channel": "channel",
    "device_type": "device", "is_foreign_transaction": "foreign", "is_new_merchant": "new", "used_vpn": "vpn",
    "ip_country_mismatch": "ip", "billing_shipping_mismatch": "billing", "is_ai_generated_scam_attempt": "scam",
}


def log(*a):
    print(f"[{(time.time() - T0) / 60:7.1f} min]", *a, flush=True)


def find_data():
    if os.environ.get("DATA_DIR"):
        return os.environ["DATA_DIR"]
    hits = [p for p in glob.glob("/kaggle/input/**/train.csv", recursive=True) if "s6e11" in p]
    assert hits, "competition train.csv not found under /kaggle/input (attach playground-series-s6e11)"
    return os.path.dirname(hits[0])


def rows_to_text(df):
    cols = [c for c in df.columns if c in SHORT]
    assert len(cols) == len(SHORT), f"unexpected columns: {sorted(set(SHORT) - set(cols))}"
    s = SHORT[cols[0]] + " " + df[cols[0]]
    for c in cols[1:]:
        s = s + ", " + SHORT[c] + " " + df[c]
    return s.tolist()


def tokenize(texts, tok):
    ids = tok(texts, add_special_tokens=False)["input_ids"]
    lens = np.array([len(x) for x in ids], dtype=np.int32)
    M = np.full((len(ids), lens.max()), tok.eos_token_id, dtype=np.int32)
    for i, x in enumerate(ids):
        M[i, :len(x)] = x
    return M, lens


class Clf(nn.Module):
    def __init__(self, name):
        super().__init__()
        from transformers import GPT2Config, GPT2Model
        if name == "tiny":
            self.body = GPT2Model(GPT2Config(n_layer=2, n_head=2, n_embd=64))
        else:
            self.body = GPT2Model.from_pretrained(name)
        self.head = nn.Linear(self.body.config.n_embd, 1)

    def forward(self, ids, mask, last):
        h = self.body(input_ids=ids, attention_mask=mask).last_hidden_state
        return self.head(h[torch.arange(h.size(0), device=h.device), last]).squeeze(-1).float()


def batches(M, L, idx, bs, dev):
    for s in range(0, len(idx), bs):
        b = idx[s:s + bs]
        lens = L[b]
        w = int(lens.max())
        ids = torch.from_numpy(M[b, :w].astype(np.int64)).to(dev, non_blocking=True)
        lt = torch.from_numpy(lens.astype(np.int64)).to(dev)
        mask = (torch.arange(w, device=dev)[None, :] < lt[:, None]).long()
        yield b, ids, mask, lt - 1


@torch.no_grad()
def predict(model, M, L, idx, dev, use_amp):
    model.eval()
    order = idx[np.argsort(L[idx], kind="stable")]  # length-sorted batches: less padding
    out = np.zeros(len(M), dtype=np.float32)
    for b, ids, mask, last in batches(M, L, order, CFG["eval_bs"], dev):
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            out[b] = model(ids, mask, last).float().cpu().numpy()
    model.train()
    return out[idx]


def run_fold(k, tr, va, M, L, y, Mt, Lt, dev, out_dir):
    torch.manual_seed(CFG["seed"] + k)
    rng = np.random.RandomState(CFG["seed"] + k)
    if CFG["neg_frac"] < 1.0:
        tr = tr[(y[tr] == 1) | (rng.rand(len(tr)) < CFG["neg_frac"])]
    use_amp = dev.type == "cuda"
    model = Clf(CFG["model"]).to(dev)
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": CFG["wd"]},
                             {"params": no_decay, "weight_decay": 0.0}], lr=CFG["lr"])
    steps = int(math.ceil(len(tr) / CFG["bs"]) * CFG["epochs"])
    warm = max(1, int(steps * CFG["warmup"]))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    lossf = nn.BCEWithLogitsLoss()
    mon = rng.choice(va, size=min(20000, len(va)), replace=False)  # quick validation monitor
    yt = torch.from_numpy(y.astype(np.float32))
    step, t_fold, run_loss = 0, time.time(), 0.0
    log(f"fold {k}: train {len(tr):,} rows, {steps:,} steps, val {len(va):,}")
    while step < steps:
        perm = rng.permutation(tr)
        for b, ids, mask, last in batches(M, L, perm, CFG["bs"], dev):
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logit = model(ids, mask, last)
            loss = lossf(logit.float(), yt[torch.from_numpy(b)].to(dev))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            run_loss = 0.98 * run_loss + 0.02 * loss.item() if step > 1 else loss.item()
            if step % 500 == 0 or step == steps or (SMOKE and step % 20 == 0):
                rate = step * CFG["bs"] / (time.time() - t_fold)
                eta = (steps - step) * CFG["bs"] / rate / 60
                msg = f"  fold {k} step {step:,}/{steps:,} loss {run_loss:.4f} {rate:,.0f} rows/s, train ETA {eta:.0f} min"
                if step % 5000 == 0 or step == steps:
                    msg += f", monitor AUC {roc_auc_score(y[mon], predict(model, M, L, mon, dev, use_amp)):.5f}"
                log(msg)
            if step >= steps:
                break
    pv = predict(model, M, L, va, dev, use_amp)
    pt = predict(model, Mt, Lt, np.arange(len(Mt)), dev, use_amp)
    np.save(os.path.join(out_dir, f"fold{k}_idx.npy"), va.astype(np.int32))
    np.save(os.path.join(out_dir, f"fold{k}_oof.npy"), pv)
    np.save(os.path.join(out_dir, f"fold{k}_test.npy"), pt)
    auc = roc_auc_score(y[va], pv)
    log(f"fold {k} AUC {auc:.5f}  ({(time.time() - t_fold) / 60:.1f} min)")
    del model, opt
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return auc, time.time() - t_fold


def assemble(out_dir, y, folds, n_test):
    if not all(os.path.exists(os.path.join(out_dir, f"fold{k}_oof.npy")) for k in range(5)):
        return
    oof, test, fa = np.zeros(len(y), dtype=np.float32), np.zeros(n_test, dtype=np.float64), []
    for k in range(5):
        idx = np.load(os.path.join(out_dir, f"fold{k}_idx.npy"))
        oof[idx] = np.load(os.path.join(out_dir, f"fold{k}_oof.npy"))
        test += np.load(os.path.join(out_dir, f"fold{k}_test.npy")) / 5
        fa.append(round(float(roc_auc_score(y[idx], oof[idx])), 5))
    np.save(os.path.join(out_dir, "oof.npy"), oof)
    np.save(os.path.join(out_dir, "test.npy"), test.astype(np.float32))
    np.save(os.path.join(out_dir, "fold_ids.npy"), folds)
    man = {"name": "gpt2_target_last", "cv_auc": float(roc_auc_score(y, oof)), "fold_auc": fa,
           "prediction_scale": "logit", "split": "StratifiedKFold(5, shuffle=True, random_state=42)", "cfg": CFG,
           "minutes": round((time.time() - T0) / 60, 1)}
    json.dump(man, open(os.path.join(out_dir, "manifest.json"), "w"), indent=1)
    log(f"assembled: CV AUC {man['cv_auc']:.5f} folds {fa}")


def main():
    from transformers import GPT2TokenizerFast
    out_dir = os.environ.get("OUT_DIR", "/kaggle/working")
    os.makedirs(out_dir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log("device", dev, "gpus", torch.cuda.device_count(), "cfg", CFG)
    d = find_data()
    tr_df = pd.read_csv(os.path.join(d, "train.csv"), dtype=str, keep_default_na=False)
    te_df = pd.read_csv(os.path.join(d, "test.csv"), dtype=str, keep_default_na=False)
    y = tr_df[TARGET].astype(float).astype(int).values  # written as "0.0"/"1.0"
    folds = np.zeros(len(y), dtype=np.int8)
    for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=CFG["fold_seed"]).split(np.zeros(len(y)), y)):
        folds[va] = k
    np.save(os.path.join(out_dir, "folds.npy"), folds)
    if SMOKE:  # small stratified subset; folds are still the full-data folds
        keep = np.sort(np.concatenate([np.where(y == 1)[0][:300], np.where(y == 0)[0][:2700]]))
        tr_df, y, folds = tr_df.iloc[keep].reset_index(drop=True), y[keep], folds[keep]
        te_df = te_df.iloc[:1000].reset_index(drop=True)
        CFG["bs"], CFG["eval_bs"] = 32, 128
    tok = GPT2TokenizerFast.from_pretrained(CFG["tokenizer"])
    texts = rows_to_text(tr_df)
    log("example row:", texts[0])
    M, L = tokenize(texts, tok)
    Mt, Lt = tokenize(rows_to_text(te_df), tok)
    log(f"tokens per row: train mean {L.mean():.1f} max {L.max()}, test max {Lt.max()}")
    log("example tokens:", [tok.decode([i]) for i in M[0, :24].tolist()])
    budget, last_fold = CFG["time_budget_h"] * 3600, None
    for k in CFG["folds"]:
        if os.path.exists(os.path.join(out_dir, f"fold{k}_oof.npy")):
            log(f"fold {k} already done, skipping")
            continue
        elapsed = time.time() - T0
        if last_fold is not None and elapsed + 1.1 * last_fold > budget:
            log(f"time guard: {elapsed / 3600:.1f} h used, a fold takes ~{last_fold / 3600:.1f} h; stopping before fold {k}")
            break
        tr, va = np.where(folds != k)[0], np.where(folds == k)[0]
        _, last_fold = run_fold(k, tr, va, M, L, y, Mt, Lt, dev, out_dir)
    if not SMOKE:
        assemble(out_dir, y, folds, len(te_df))
    log("done")


if __name__ == "__main__":
    main()
