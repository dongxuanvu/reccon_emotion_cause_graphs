import csv
import hashlib
import json

import numpy as np
import torch
from sklearn.metrics import f1_score, precision_score, recall_score

from research.graph import dataset
from research.predict import load_model, predict
from research.prepare import CONFIG, OUT, cleaned_dialogues, open_encoder
from research.train import probabilities
from research.reccon import ROOT, write_json


def main():
    torch.set_num_threads(CONFIG["threads"])
    for item in json.loads((ROOT / "research/assets.json").read_text(encoding="utf8")):
        assert hashlib.sha256((ROOT / item["path"]).read_bytes()).hexdigest() == item["sha256"]
    ds, _ = cleaned_dialogues()
    tokenizer, encoder = open_encoder()
    encoder_count = sum(p.numel() for p in encoder.parameters())
    with (OUT / "runs.csv").open(encoding="utf8") as f:
        runs = {(r["split"], r["variant"], int(r["seed"]), r["gap"]): r for r in csv.DictReader(f)}
    checks = 0
    counts = {}
    for s in ("valid", "test", "iemocap"):
        data = dataset(s, ds[s])
        with (OUT / f"{s}_scores.csv").open(encoding="utf8") as f:
            saved = list(csv.DictReader(f))
        assert [(r["dialogue"], int(r["target"]), int(r["candidate"]), int(r["gold"])) for r in saved] == list(
            zip(data.dialogue, data.turn+1, data.source+1, data.labels.numpy()))
        gap = data.turn-data.source
        masks = {"all": gap>=0, "0": gap==0, "1": gap==1, "2-3": np.isin(gap, [2,3]), "4+": gap>=4}
        for v in ["near", *CONFIG["variants"]]:
            for seed in ([0] if v=="near" else CONFIG["seeds"]):
                if v=="near":
                    p, threshold = (gap<=1).astype(float), .5
                else:
                    model, ckpt = load_model(v, seed)
                    p, threshold = probabilities(model, data), ckpt["threshold"]
                    counts[v] = sum(x.numel() for x in model.parameters()) + encoder_count
                    assert counts[v] == ckpt["total"] < 10**9
                    if s=="valid":
                        best = max(CONFIG["thresholds"], key=lambda t: (
                            f1_score(data.labels, p>=t, average="macro"), -abs(t-.5)))
                        assert threshold == best
                np.testing.assert_allclose(p, [float(row[f"{v}-{seed}"]) for row in saved], atol=1e-6, rtol=0)
                for name, use in masks.items():
                    y, pred = data.labels.numpy()[use], p[use]>=threshold
                    row = runs[s,v,seed,name]
                    actual = [f1_score(y,pred,average="macro"), f1_score(y,pred,zero_division=0),
                              precision_score(y,pred,zero_division=0), recall_score(y,pred,zero_division=0)]
                    np.testing.assert_allclose(actual, [float(row[k]) for k in ("macro","f1","precision","recall")], atol=1e-10)
                    checks += 1
        # Suy luận lại từ văn bản thuần và thử đổi một câu sau đích.
        i = int(np.flatnonzero((data.turn>=4) & (data.source==0))[0])
        did, target = data.dialogue[i], int(data.turn[i])+1
        raw = ds[s][did][:target]
        bare = [{k:u[k] for k in ("speaker","utterance")} for u in raw]
        bare[-1]["emotion"] = raw[-1]["emotion"]
        after = bare + [{"speaker":"X","utterance":"A future utterance that must have no effect."}]
        model, _ = load_model("semantic",42)
        fresh, edge = predict(after,target,model,tokenizer,encoder)
        chosen = [r for r in saved if r["dialogue"]==did and int(r["target"])==target]
        np.testing.assert_allclose(fresh,[float(r["semantic-42"]) for r in chosen],atol=2e-5,rtol=0)
        assert edge == int(chosen[0]["semantic_source"])
    assert counts["lag4"] == counts["semantic"]
    status = dict(result="PASS", checkpoints=12, splits=["valid","test","iemocap"],
                  metric_groups=checks, total_parameters=counts, raw_text_prefixes_checked=3)
    write_json(OUT / "verification.json",status)
    print(status)


if __name__=="__main__":
    main()
