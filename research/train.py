import copy
import json

import numpy as np
import torch

from research.graph import CauseModel, dataset
from research.prepare import CONFIG, OUT, cleaned_dialogues
from research.reccon import ROOT, write_json

MODELS = ROOT / "models/research"


def metrics(y, pred):
    tn, fp, fn, tp = np.bincount(2 * np.asarray(y, dtype=int) + np.asarray(pred, dtype=int), minlength=4)
    def ratio(a, b):
        return float(a / b) if b else 0.
    pos = ratio(2*tp, 2*tp+fp+fn)
    neg = ratio(2*tn, 2*tn+fp+fn)
    return dict(n=int(tn+fp+fn+tp), TP=int(tp), FP=int(fp), FN=int(fn), TN=int(tn),
                precision=ratio(tp, tp+fp), recall=ratio(tp, tp+fn), f1=pos, macro=(pos+neg)/2)


@torch.inference_mode()
def probabilities(model, data):
    model.eval()
    return np.concatenate([model.batch(data, rows).sigmoid().numpy()
                           for rows in torch.arange(len(data.labels)).split(CONFIG["batch_pairs"])])


def fit(variant, seed, train, valid, encoder_params):
    torch.manual_seed(seed)
    model = CauseModel(variant)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])
    balance = (len(train.labels) - train.labels.sum()) / train.labels.sum()
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=balance)
    y = valid.labels.numpy()
    best_score, best_epoch = -1., 0
    best_state = None
    history = []
    for epoch in range(1, CONFIG["epochs"] + 1):
        model.train()
        total = 0.
        for rows in torch.randperm(len(train.labels)).split(CONFIG["batch_pairs"]):
            optimizer.zero_grad()
            loss = loss_fn(model.batch(train, rows), train.labels[rows])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach()) * len(rows)
        score = metrics(y, probabilities(model, valid) >= 0.5)["macro"]
        history.append(dict(epoch=epoch, loss=total/len(train.labels), valid_macro_at_half=score))
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_state = copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= CONFIG["patience"]:
            break
    model.load_state_dict(best_state)
    probs = probabilities(model, valid)
    threshold = max(CONFIG["thresholds"], key=lambda t: (metrics(y, probs >= t)["macro"], -abs(t-.5)))
    params = sum(p.numel() for p in model.parameters())
    if params + encoder_params >= 1_000_000_000:
        raise ValueError("Vượt giới hạn tham số của đề")
    ckpt = dict(variant=variant, seed=seed, threshold=threshold, config=CONFIG, epoch=best_epoch,
                trainable=params, total=params+encoder_params, state=best_state)
    path = MODELS / f"{variant}-{seed}.pt"
    torch.save(ckpt, path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)
    write_json(OUT / "history" / f"{variant}-{seed}.json", history)
    print(variant, seed, "epoch", best_epoch, "threshold", threshold, flush=True)


def main():
    torch.set_num_threads(CONFIG["threads"])
    torch.use_deterministic_algorithms(True)
    data, _ = cleaned_dialogues()
    train, valid = (dataset(s, data[s]) for s in ("train", "valid"))
    audit = json.loads((OUT / "audit.json").read_text(encoding="utf8"))
    MODELS.mkdir(parents=True, exist_ok=True)
    for variant in CONFIG["variants"]:
        for seed in CONFIG["seeds"]:
            fit(variant, seed, train, valid, audit["encoder_parameters"])


if __name__ == "__main__":
    main()
