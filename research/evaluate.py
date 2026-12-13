import csv
from collections import defaultdict

import numpy as np
import torch

from research.graph import dataset
from research.predict import load_model
from research.prepare import CONFIG, OUT, cleaned_dialogues
from research.train import metrics, probabilities
from research.reccon import write_json


def csv_rows(path, rows):
    with path.open("w", newline="", encoding="utf8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def coverage(data):
    gap = data.turn - data.source
    gold = data.labels.numpy().astype(bool)
    lag = gap == 4
    sem = (gap >= 4) & (data.source == data.semantic_source)
    return dict(eligible=int(lag.sum()), positives=int((gold & (gap >= 4)).sum()),
                lag4=int((gold & lag).sum()), semantic=int((gold & sem).sum()),
                shared=int((gold & sem & lag).sum()),
                expected_random=float((1 / (data.turn[gold & (gap >= 4)]-3)).sum()))


def paired_interval(data, predicted):
    # Lấy mẫu lại hội thoại; giữ nguyên cặp dự đoán và cả ba seed trong mỗi mẫu.
    ids, inverse = np.unique(data.dialogue, return_inverse=True)
    by_model = {}
    for variant in ("lag4", "semantic"):
        counts = []
        for seed in CONFIG["seeds"]:
            code = 2 * data.labels.numpy().astype(int) + predicted[f"{variant}-{seed}"]
            counts.append(np.bincount(4*inverse+code, minlength=4*len(ids)).reshape(-1, 4))
        by_model[variant] = np.array(counts)
    def macro(tables):
        tn, fp, fn, tp = tables.T
        return (tp/np.maximum(2*tp+fp+fn, 1) + tn/np.maximum(2*tn+fp+fn, 1)).mean()
    rng = np.random.default_rng(42)
    differences = []
    for _ in range(2000):
        indices = rng.integers(len(ids), size=len(ids))
        differences.append(macro(by_model["semantic"][:, indices].sum(1)) -
                           macro(by_model["lag4"][:, indices].sum(1)))
    return np.quantile(differences, [.025, .975]).tolist()


def examples(data, dialogues, predicted):
    gold = data.labels.numpy().astype(bool)
    sem, lag = predicted["semantic-42"], predicted["lag4-42"]
    long_edge = (data.source == data.semantic_source) & (data.turn-data.source >= 4)
    cases = {}
    for name, mask in [("recovered", gold & sem & ~lag), ("false_positive", ~gold & sem & ~lag),
                       ("missed", gold & lag & ~sem)]:
        rows = np.flatnonzero(long_edge & (data.turn-data.source > 4) & mask)
        if not len(rows):
            continue
        i = rows[0]
        d, t, c = data.dialogue[i], data.turn[i], data.source[i]
        cases[name] = dict(dialogue=str(d), target=int(t)+1, candidate=int(c)+1,
                           gold=int(gold[i]), lag4=int(lag[i]), semantic=int(sem[i]),
                           target_text=dialogues[d][t]["utterance"], candidate_text=dialogues[d][c]["utterance"])
    return cases


def main():
    torch.set_num_threads(CONFIG["threads"])
    dialogues, _ = cleaned_dialogues()
    results, mean_rows, diagnostics = [], [], {}
    for split, ds in dialogues.items():
        data = dataset(split, ds)
        diagnostics[split] = {"coverage": coverage(data)}
        if split == "train":
            continue
        gap = data.turn - data.source
        masks = {"all": gap >= 0, "0": gap == 0, "1": gap == 1, "2-3": (gap >= 2) & (gap <= 3), "4+": gap >= 4}
        cols = dict(dialogue=data.dialogue, target=data.turn+1, candidate=data.source+1,
                    gold=data.labels.numpy().astype(int), semantic_source=data.semantic_source+1)
        predicted = {}
        groups = defaultdict(list)
        for variant in ["near", *CONFIG["variants"]]:
            for seed in ([0] if variant == "near" else CONFIG["seeds"]):
                if variant == "near":
                    p, threshold = (gap <= 1).astype(float), .5
                else:
                    model, ckpt = load_model(variant, seed)
                    p, threshold = probabilities(model, data), ckpt["threshold"]
                key = f"{variant}-{seed}"
                cols[key] = p
                predicted[key] = p >= threshold
                for label, mask in masks.items():
                    row = metrics(cols["gold"][mask], predicted[key][mask])
                    results.append(dict(split=split, variant=variant, seed=seed, threshold=threshold, gap=label, **row))
                    groups[variant, label].append(row)
        for (variant, label), rows in groups.items():
            summary = dict(split=split, variant=variant, gap=label, n=rows[0]["n"], positives=rows[0]["TP"]+rows[0]["FN"])
            for key in ("macro", "f1", "precision", "recall"):
                values = [r[key] for r in rows]
                summary[key] = float(np.mean(values))
                summary[key+"_sd"] = float(np.std(values, ddof=1)) if len(rows)>1 else 0.
            mean_rows.append(summary)
        with (OUT / f"{split}_scores.csv").open("w", encoding="utf8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(cols)
            writer.writerows(zip(*cols.values()))
        if split != "valid":
            diagnostics[split]["paired_macro_delta_95"] = paired_interval(data, predicted)
            diagnostics[split]["examples_seed42"] = examples(data, ds, predicted)
    csv_rows(OUT / "runs.csv", results)
    csv_rows(OUT / "summary.csv", mean_rows)
    write_json(OUT / "diagnostics.json", diagnostics)
    print("Saved runs, averages, probabilities, coverage and paired intervals.")


if __name__ == "__main__":
    main()
