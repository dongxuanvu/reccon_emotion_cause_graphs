import csv
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from research.prepare import OUT, cleaned_dialogues
from research.reccon import ROOT, emotion, labelled_pairs, write_json

NAMES = {"near": "Quy tắc gần", "pair": "MiniLM theo cặp", "local": "Đồ thị gần",
         "lag4": "Gần + cạnh cách 4", "semantic": "Gần + cạnh ngữ nghĩa"}


def pct(value):
    return f"{100*float(value):.2f}".replace(".", ",")


def main():
    dialogues, _ = cleaned_dialogues()
    stats = {}
    for split, ds in dialogues.items():
        emotions, distances, types = Counter(), Counter(), Counter()
        targets = multiple = no_cause = 0
        for turns in ds.values():
            emotions.update(emotion(u) for u in turns)
            count = Counter()
            for t, c, y in labelled_pairs(turns):
                if y:
                    distances[t-c] += 1
                    count[t] += 1
            for i, u in enumerate(turns):
                if emotion(u) != "neutral":
                    targets += 1
                    multiple += count[i] > 1
                    no_cause += count[i] == 0
                    types.update(set(u.get("type", [])))
        stats[split] = dict(emotions=emotions, gaps=distances, cause_types=types, targets=targets,
                            multiple=multiple, no_cause=no_cause, median_turns=float(np.median([len(v) for v in ds.values()])))
    write_json(OUT / "eda.json", stats)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
    names, counts = zip(*sorted(stats["train"]["emotions"].items(), key=lambda item: item[1]))
    ax.barh(names, counts, color="#286a63")
    ax.set(xlabel="Số lượt thoại", title="Cảm xúc trên DD train đã làm sạch")
    for s, name, shift, color in [("train","DD train",-.18,"#286a63"), ("iemocap","IE test",.18,"#b96039")]:
        gaps = stats[s]["gaps"]
        bins = [gaps[0], gaps[1], gaps[2]+gaps[3], sum(n for k,n in gaps.items() if k>=4)]
        bx.bar(np.arange(4)+shift, np.array(bins)*100/sum(bins), .36, label=name, color=color)
    bx.set(xticks=range(4), xticklabels=["0", "1", "2–3", "≥4"], xlabel="Khoảng cách đến đích",
           ylabel="% trên số cặp dương của từng tập", title="Vị trí của lượt nguyên nhân")
    bx.legend(frameon=False)
    for axis in (ax,bx):
        axis.spines[["top","right"]].set_visible(False)
    fig.savefig(OUT / "eda.png", dpi=180)
    plt.close(fig)

    with (OUT / "summary.csv").open(encoding="utf8") as f:
        rows = {(r["variant"], r["split"], r["gap"]): r for r in csv.DictReader(f)}
    def table(header, body):
        cols = "l" + "r"*(len(header)-1)
        lines = [r"\begin{tabular}{" + cols + "}", r"\toprule", " & ".join(header)+r"\\", r"\midrule"]
        lines.extend(" & ".join(row)+r"\\" for row in body)
        return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"])
    overall, distant = [], []
    for v, name in NAMES.items():
        entries = []
        for s in ("valid", "test", "iemocap"):
            r = rows[v,s,"all"]
            cell = pct(r["macro"])
            if v != "near":
                cell += r" $\pm$ "+ pct(r["macro_sd"])
            entries.append(cell)
        overall.append([name, *entries, pct(rows[v,"test","all"]["f1"])])
        distant.append([name, *[pct(rows[v,s,"4+"][key]) for s in ("test","iemocap") for key in ("precision","recall","f1")]])
    dd_groups = [[g]+[pct(rows[v,"test",g][k]) for v in ("lag4","semantic") for k in ("precision","recall")]
                 for g in ("0","1","2-3","4+")]
    commands = {
        "overalltable": table(["Phương pháp","DD valid","DD test","IE test",r"DD $F1_+$"], overall),
        "fartable": table(["Phương pháp","P (DD)","R (DD)","F1 (DD)","P (IE)","R (IE)","F1 (IE)"], distant),
        "gaptable": table(["Khoảng cách","P cách 4","R cách 4","P ngữ nghĩa","R ngữ nghĩa"], dd_groups),
    }
    path = ROOT / "report/research_tables.tex"
    path.write_text("\n\n".join(r"\newcommand{\%s}{%s}" % (key, val) for key,val in commands.items()), encoding="utf8")


if __name__ == "__main__":
    main()
