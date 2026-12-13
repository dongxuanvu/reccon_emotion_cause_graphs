import argparse
import json
from pathlib import Path

import numpy as np
import torch

from research.graph import CauseModel, neighbors, pair_info
from research.prepare import CONFIG, encode, open_encoder
from research.train import MODELS
from research.reccon import ROOT, emotion


def load_model(variant, seed):
    saved = torch.load(MODELS / f"{variant}-{seed}.pt", map_location="cpu", weights_only=True)
    if saved["variant"] != variant or saved["seed"] != seed or saved["config"] != CONFIG:
        raise ValueError("Checkpoint và cấu hình khác nhau.")
    model = CauseModel(variant)
    model.load_state_dict(saved["state"])
    return model.eval(), saved


@torch.inference_mode()
def predict(turns, target, model, tokenizer, encoder):
    if not 1 <= target <= len(turns):
        raise ValueError("Lượt đích đánh số từ 1 và phải có trong hội thoại.")
    prefix = turns[:target]
    if not prefix[-1].get("emotion") or emotion(prefix[-1]) == "neutral":
        raise ValueError("Cung cấp cảm xúc khác neutral cho lượt đích.")
    x = encode([u["utterance"] for u in prefix], tokenizer, encoder)
    context, semantic = neighbors([u["speaker"] for u in prefix], x)
    t, c = np.full(target, target-1), np.arange(target)
    extra = pair_info(prefix, x, t, c)
    score = model(*[torch.from_numpy(a) for a in (context, t, c, extra)]).sigmoid().numpy()
    return score, int(semantic[-1]) + 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dialogue", type=Path, nargs="?", default=ROOT / "examples/graph_dialogue.json")
    parser.add_argument("--target", type=int, default=6)
    parser.add_argument("--variant", choices=CONFIG["variants"], default="semantic")
    parser.add_argument("--seed", type=int, choices=CONFIG["seeds"], default=42)
    args = parser.parse_args()
    torch.set_num_threads(CONFIG["threads"])
    turns = json.loads(args.dialogue.read_text(encoding="utf-8-sig"))
    model, saved = load_model(args.variant, args.seed)
    scores, source = predict(turns, args.target, model, *open_encoder())
    print(f"{args.variant} | seed {args.seed} | threshold {saved['threshold']:.2f}")
    if source and args.variant == "semantic":
        print(f"Semantic edge: {source} -> {args.target}")
    for i, score in enumerate(scores):
        print(f"{i+1:2d}  {score:.3f}  y={int(score >= saved['threshold'])}  {turns[i]['utterance']}")


if __name__ == "__main__":
    main()
