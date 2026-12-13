from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from research.prepare import CACHE, CONFIG
from research.reccon import emotion, labelled_pairs

EMOTIONS = ("anger", "disgust", "fear", "happiness", "sadness", "surprise", "excited")
RELATIONS = {"pair": [0], "local": [0, 1, 2], "lag4": [0, 1, 2, 3], "semantic": [0, 1, 2, 4]}


def neighbors(speakers, vectors):
    # 0: bản thân, 1/2: gần cùng/khác người nói, 3/4: xa cố định/gần nghĩa.
    context = np.zeros((len(speakers), 5, vectors.shape[1]), dtype=np.float32)
    context[:, 0] = vectors
    semantic = np.full(len(speakers), -1)
    for i, speaker in enumerate(speakers):
        local = range(max(0, i-3), i)
        for relation, same in [(1, True), (2, False)]:
            indices = [j for j in local if (speaker == speakers[j]) == same]
            if indices:
                context[i, relation] = vectors[indices].mean(axis=0)
        if i >= 4:
            semantic[i] = np.argmax(vectors[:i-3] @ vectors[i])
            context[i, 3] = vectors[i-4]
            context[i, 4] = vectors[semantic[i]]
    return context, semantic


def pair_info(turns, vectors, target, candidate):
    gaps = target - candidate
    speakers = np.array([u["speaker"] for u in turns])
    emotions = np.array([emotion(turns[i]) for i in target])
    buckets = np.digitize(gaps, [1, 2, 3, 4, 6, 10])
    return np.column_stack([emotions[:, None] == EMOTIONS, np.eye(7)[buckets],
                            speakers[target] == speakers[candidate], np.log1p(gaps),
                            (vectors[target] * vectors[candidate]).sum(axis=1)]).astype("float32")


@dataclass
class Pairs:
    nodes: torch.Tensor
    target: torch.Tensor
    candidate: torch.Tensor
    extra: torch.Tensor
    labels: torch.Tensor
    dialogue: np.ndarray
    turn: np.ndarray
    source: np.ndarray
    semantic_source: np.ndarray


def dataset(split, dialogues):
    nodes, targets, candidates, extras, labels = [], [], [], [], []
    names, turns_t, turns_c, selected = [], [], [], []
    offset = 0
    with np.load(CACHE / f"{split}.npz") as archive:
        for did, turns in dialogues.items():
            vectors = archive[did]
            pairs = list(labelled_pairs(turns))
            if not pairs:
                continue
            t, c, y = np.array(pairs).T
            context, semantic = neighbors([u["speaker"] for u in turns], vectors)
            nodes.append(context)
            targets.append(t + offset)
            candidates.append(c + offset)
            extras.append(pair_info(turns, vectors, t, c))
            labels.append(y.astype("float32"))
            names.extend([did] * len(y))
            turns_t.append(t)
            turns_c.append(c)
            selected.append(semantic[t])
            offset += len(turns)
    arrays = [np.concatenate(xs) for xs in (nodes, targets, candidates, extras, labels)]
    return Pairs(*[torch.from_numpy(a) for a in arrays], np.array(names),
                 np.concatenate(turns_t), np.concatenate(turns_c), np.concatenate(selected))


class CauseModel(nn.Module):
    def __init__(self, variant, hidden=None, dropout=None):
        super().__init__()
        h = CONFIG["hidden"] if hidden is None else hidden
        self.channels = RELATIONS[variant]
        # Ghép các vector trung bình rồi nhân ma trận tương đương cộng W_r * mean_r.
        self.node = nn.Sequential(nn.Linear(384 * len(self.channels), h), nn.ReLU(), nn.LayerNorm(h))
        self.head = nn.Sequential(nn.Linear(4*h + len(EMOTIONS) + 10, h), nn.ReLU(),
                                  nn.Dropout(CONFIG["dropout"] if dropout is None else dropout), nn.Linear(h, 1))

    def forward(self, context, t, c, extra):
        unique, index = torch.unique(torch.cat((t, c)), return_inverse=True)
        h = self.node(context[unique][:, self.channels].flatten(1))
        ht, hc = h[index].chunk(2)
        return self.head(torch.cat((ht, hc, abs(ht-hc), ht*hc, extra), dim=1)).flatten()

    def batch(self, data, rows):
        return self(data.nodes, data.target[rows], data.candidate[rows], data.extra[rows])
