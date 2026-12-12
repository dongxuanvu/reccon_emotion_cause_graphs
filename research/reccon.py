import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = {
    "train": "dailydialog_train.json",
    "valid": "dailydialog_valid.json",
    "test": "dailydialog_test.json",
    "iemocap": "iemocap_test.json",
}
HASHES = {
    "train": "b05bdc8363a57ecb6f8e7ab5f9e0eba227f0fe24cb9eb70d9e78f96e4a45457a",
    "valid": "e2fdbec102c2463ee86ccc2088d50fdcfe2eba5c6129bf6071476908bf453b1e",
    "test": "0356f0bd2eb8097ff983ff23d9cab5dced525406f3e633d4b24f925f4507c800",
    "iemocap": "9309bb007cae86235f48c39cf48e686c500d2d19b82d4b3ced01966e18f97571",
}
EVIDENCE = "expanded emotion cause evidence"
ALIASES = {"happy": "happiness", "happines": "happiness", "sad": "sadness",
           "angry": "anger", "surprised": "surprise"}


def load_split(split):
    path = ROOT / "data" / FILES[split]
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != HASHES[split]:
        raise ValueError(f"Sai SHA-256 của {path.name}. Hãy chạy python -m research.prepare --assets-only.")
    dialogues = {}
    for dialogue_id, (turns,) in json.loads(raw).items():
        if [u["turn"] for u in turns] != list(range(1, len(turns) + 1)):
            raise ValueError(f"Số lượt không liên tục ở {dialogue_id}")
        dialogues[dialogue_id] = turns
    return dialogues


def emotion(turn):
    value = turn["emotion"].lower().strip()
    return ALIASES.get(value, value)


def labelled_pairs(turns):
    # Phần tính đặc trưng dùng chỉ số từ 0
    for target, turn in enumerate(turns):
        if emotion(turn) == "neutral":
            continue
        causes = {v for v in turn.get(EVIDENCE, []) if type(v) is int}
        for candidate in range(target + 1):
            yield target, candidate, int(candidate + 1 in causes)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
