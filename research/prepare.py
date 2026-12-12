import argparse
import csv
import hashlib
import json
import os
import re
from urllib.request import urlopen

import numpy as np
import torch

from research.reccon import FILES, ROOT, labelled_pairs, load_split, write_json

OUT = ROOT / "results" / "research"
CACHE = ROOT / "data" / "research"
ENCODER = ROOT / "models" / "encoder"
CONFIG = json.loads((ROOT / "research/config.json").read_text(encoding="utf8"))


def assets():
    items = json.loads((ROOT / "research/assets.json").read_text(encoding="utf8"))
    for item in items:
        path = ROOT / item["path"]
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"]:
            continue
        with urlopen(item["url"], timeout=90) as stream:
            payload = stream.read()
        if hashlib.sha256(payload).hexdigest() != item["sha256"]:
            raise ValueError(f"Sai SHA-256: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        tmp.write_bytes(payload)
        tmp.replace(path)


def cleaned_dialogues():
    data = {s: load_split(s) for s in FILES}
    def signature(turns):
        return tuple(" ".join(u["utterance"].lower().split()) for u in turns)
    seen = {signature(turns) for s in ("valid", "test") for turns in data[s].values()}
    removed = [d for d, turns in data["train"].items() if signature(turns) in seen]
    data["train"] = {d: turns for d, turns in data["train"].items() if d not in removed}
    return data, removed


def audit_fold(split, dialogues, removed):
    path = ROOT / f"data/fold1/dailydialog_classification_{split}_without_context.csv"
    expected = {(d, t, c): y for d, turns in dialogues.items() for t, c, y in labelled_pairs(turns)}
    unique = {}
    future = overlap = count = 0
    with path.open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            count += 1
            m = re.fullmatch(r"dailydialog_(.+)_utt_(\d+)_(?:true|impossible)_cause_utt_(\d+)(?:_span_\d+)?", row["id"])
            if not m:
                raise ValueError(row["id"])
            d, t, c = m[1], int(m[2]) - 1, int(m[3]) - 1
            if c > t:
                future += 1
            elif d in removed:
                overlap += 1
            else:
                key = d, t, c
                if expected.get(key) != int(row["labels"]):
                    raise ValueError(f"Nhãn lệch JSON: {key}")
                unique[key] = int(row["labels"])
    if unique != expected:
        raise ValueError("Danh sách cặp không khớp Fold 1.")
    return dict(official_rows=count, future=future, overlap=overlap,
                duplicates=count-future-overlap-len(unique), pairs=len(unique), positive=sum(unique.values()))


def open_encoder():
    os.environ.setdefault("HF_HOME", str(ROOT / "tmp/huggingface"))
    from transformers import AutoModel, AutoTokenizer
    return (AutoTokenizer.from_pretrained(ENCODER, local_files_only=True),
            AutoModel.from_pretrained(ENCODER, local_files_only=True).eval())


@torch.inference_mode()
def encode(texts, tokenizer, model):
    batches = []
    for start in range(0, len(texts), 32):
        tokens = tokenizer(texts[start:start+32], padding=True, truncation=True, max_length=128, return_tensors="pt")
        states = model(**tokens).last_hidden_state
        mask = tokens.attention_mask.unsqueeze(-1)
        pooled = (states * mask).sum(1) / mask.sum(1)
        batches.append(torch.nn.functional.normalize(pooled, dim=1).numpy())
    return np.concatenate(batches)


def main():
    torch.set_num_threads(CONFIG["threads"])
    assets()
    data, removed = cleaned_dialogues()
    tokenizer, model = open_encoder()
    audit = {"encoder_parameters": sum(p.numel() for p in model.parameters()),
             "excluded_train": removed, "splits": {}}
    CACHE.mkdir(parents=True, exist_ok=True)
    for split, dialogues in data.items():
        if split == "iemocap":
            labels = [y for turns in dialogues.values() for _, _, y in labelled_pairs(turns)]
            stats = {"pairs": len(labels), "positive": sum(labels)}
        else:
            stats = audit_fold(split, dialogues, set(removed) if split == "train" else set())
        texts = [u["utterance"] for turns in dialogues.values() for u in turns]
        matrix = encode(texts, tokenizer, model)
        cuts = np.cumsum([len(d) for d in dialogues.values()])[:-1]
        with (CACHE / f"{split}.tmp").open("wb") as f:
            np.savez(f, **dict(zip(dialogues, np.split(matrix, cuts))))
        (CACHE / f"{split}.tmp").replace(CACHE / f"{split}.npz")
        audit["splits"][split] = dict(dialogues=len(dialogues), turns=len(texts), **stats)
        print(split, audit["splits"][split], flush=True)
    write_json(OUT / "audit.json", audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets-only", action="store_true", help="Chỉ lấy và kiểm tra dữ liệu, tokenizer và encoder.")
    if parser.parse_args().assets_only:
        assets()
    else:
        main()
