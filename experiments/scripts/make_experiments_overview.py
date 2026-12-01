#!/usr/bin/env python3
"""Generate experiments/README.md with overview tables of the experiments.

Walks experiments/classification_results/ and experiments/models/ and writes
tables showing which parameter setups were run on which data.

Folder layout it understands:
  classification_results/<method>/<embedder>/[train|wikipedia]/[<setup>]/<DATA>_<setup>_<strategy>
  models/<corpus>/<method>/[weddings/]<setup>
where <setup> holds tokens like "all-subsampled", "no-KO", "min10" (min topic size)
and "topics20" (nr_topics, "auto" if missing), and <strategy> is "gap" or "fifth".

Usage:  python make_experiments_readme.py [EXPERIMENTS_DIR] [-o README.md]
Only the standard library is used.
"""
import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

STRATEGIES = ("gap", "fifth")


def parse_setup(text, embedder=""):
    """Split a setup string like 'all-subsampled_min10_topics20' into fields."""
    if embedder and text.startswith(embedder):
        text = text[len(embedder):].lstrip("_")
    m_min = re.search(r"min(\d+)", text)
    m_top = re.search(r"topics(\d+)", text)
    subset = re.sub(r"_?(min\d+|topics\d+)", "", text).strip("_")
    return {
        "subset": subset or "all",
        "min": int(m_min.group(1)) if m_min else None,
        "topics": int(m_top.group(1)) if m_top else None,
    }


def setup_label(s):
    if s["subset"] == "all" and s["min"] is None and s["topics"] is None:
        return "-"
    parts = [s["subset"]]
    if s["min"] is not None:
        parts.append(f"min {s['min']}")
    parts.append(f"topics {s['topics']}" if s["topics"] is not None else "topics auto")
    return ", ".join(parts)


def setup_key(s):
    return (s["subset"], s["min"] or 0, s["topics"] or 0)


def read_summary(path):
    """Return {model_name: macro_f1_mean} from complete_summary.csv."""
    scores = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                scores[row["model"]] = float(row["cv_macro_f1_mean"])
            except (KeyError, ValueError):
                pass
    return scores


def topic_sizes(model_dir):
    """Song counts per topic, largest first, and the total number of songs.

    Uses the final topic assignment in summary.csv (outliers already reassigned),
    i.e. the labels the classifiers are trained on. Falls back to topic_info.csv.
    """
    counts = defaultdict(int)
    summary, info = model_dir / "summary.csv", model_dir / "topic_info.csv"
    if summary.exists():
        with open(summary, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                counts[row.get("assigned_topic")] += 1
    elif info.exists():
        with open(info, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("Topic") != "-1":
                    counts[row.get("Topic")] = int(row["Count"])
    sizes = sorted(counts.values(), reverse=True)
    return sizes, sum(sizes)


def fmt_top3(model_dir):
    if model_dir is None or not model_dir.is_dir():
        return ""
    sizes, total = topic_sizes(model_dir)
    if not total:
        return ""
    return f"{' / '.join(str(n) for n in sizes[:3])} (of {total}, top {100 * sizes[0] / total:.0f}%)"


def data_key(d):
    # Language codes first (alphabetical), other datasets (e.g. weddings) after.
    return (not (len(d) == 2 and d.isupper()), d)


def collect_classification(root):
    """One record per result folder (a folder that contains complete_summary.csv)."""
    records = []
    for summary in sorted(root.rglob("complete_summary.csv")):
        leaf_dir = summary.parent
        parts = leaf_dir.relative_to(root).parts
        if len(parts) < 3:
            continue
        method, embedder, leaf = parts[0], parts[1], parts[-1]
        middle = list(parts[2:-1])
        corpus = middle.pop(0) if middle and middle[0] in ("train", "wikipedia") else "train"

        data, _, rest = leaf.partition("_")
        strategy = "-"
        for s in STRATEGIES:
            if rest == s or rest.endswith("_" + s):
                strategy = s
                rest = rest[: -len(s)].rstrip("_")
                break

        records.append({
            "group": f"{method} / {embedder} / {corpus}",
            "folder": "/".join(parts[:3] if corpus == parts[2] else parts[:2]),
            "setup": parse_setup(rest, embedder),
            "strategy": strategy,
            "data": data,
            "scores": read_summary(summary),
            "path": leaf_dir,
            # Matching topic model, e.g. models/train/translation/all-subsampled_min10
            "model_dir": (root.parent / "models" / corpus / method / rest) if rest else None,
        })
    return records


def pretty(model):
    return model.replace("_", " ")


def fmt_cell(scores, models, best):
    """'Linear / RBF' scores; the best score per model in this column is bold."""
    if not scores:
        return "✓"
    cells = []
    for m in models:
        if m not in scores:
            cells.append("–")
            continue
        v = f"{scores[m]:.3f}"
        cells.append(f"**{v}**" if best.get(m) is not None and round(scores[m], 3) == best[m] else v)
    return " / ".join(cells)


def classification_section(records, root_name):
    out = ["## Classification experiments", ""]
    models = sorted({m for r in records for m in r["scores"]})
    cell_format = " / ".join(f"{pretty(m)} macro F1" for m in models)
    legend = (f"Each cell is **{cell_format}** (cross-validated, mean over folds). "
              f"The highest {' and the highest '.join(pretty(m) for m in models)} score "
              f"in each data column is in **bold**. An empty cell means the setup was not run on that data.")
    out += [
        "How to read the tables:",
        "",
        f"- Each cell is **{cell_format}**: the macro-averaged F1 score from cross-validation "
        "(mean over folds), read from `complete_summary.csv`.",
        f"- In each data column, the highest {' score and the highest '.join(pretty(m) for m in models)} "
        "score are in **bold** (separately for each model).",
        "- An empty cell means the setup was not run on that data.",
        "- *Top-3 topics*: number of songs in the three largest topics of the topic model used for "
        "that setup (from `models/<corpus>/<method>/<setup>/summary.csv`), the total number of songs, "
        "and the share of the largest topic. A large share means one dominant topic and many small ones.",
        "- Subsampling strategy: `gap` = subsample classes above the largest frequency gap, "
        "`fifth` = subsample the top 4 classes to the size of the 5th.",
        "",
    ]
    groups = defaultdict(list)
    for r in records:
        groups[r["group"]].append(r)

    for group in sorted(groups):
        recs = groups[group]
        datas = sorted({r["data"] for r in recs}, key=data_key)
        table = defaultdict(dict)  # (setup_label, strategy) -> data -> scores
        order = {}
        top3 = {}
        best = defaultdict(dict)  # data -> model -> best score (rounded as shown)
        for r in recs:
            row = (setup_label(r["setup"]), r["strategy"])
            order[row] = (setup_key(r["setup"]), r["strategy"])
            table[row][r["data"]] = r["scores"]
            top3.setdefault(row, fmt_top3(r["model_dir"]))
            for m, v in r["scores"].items():
                best[r["data"]][m] = max(best[r["data"]].get(m, -1), round(v, 3))

        out += [f"### {group}", "",
                f"Folder: `{root_name}/{recs[0]['folder']}`", "",
                legend, "",
                "| Setup | Top-3 topics | Subsampling | " + " | ".join(
                    f"{d} ({' / '.join(pretty(m).split()[0] for m in models)})" for d in datas) + " |",
                "|---|---|---|" + "---|" * len(datas)]
        for row in sorted(table, key=lambda k: order[k]):
            cells = [fmt_cell(table[row][d], models, best[d]) if d in table[row] else ""
                     for d in datas]
            out.append(f"| {row[0]} | {top3[row]} | {row[1]} | " + " | ".join(cells) + " |")
        out.append("")
    return out


def count_topics(model_dir):
    info = model_dir / "topic_info.csv"
    if not info.exists():
        return ""
    with open(info, newline="") as f:
        n = sum(1 for _ in csv.reader(f)) - 1
    return str(n)


def models_section(models_root):
    out = ["## Topic models", "",
           "BERTopic models found in `models/` (`min` = min topic size, "
           "`topics` = nr_topics). *Topics found* = rows in `topic_info.csv` (incl. outlier topic -1). "
           "*Top-3 topics* as above.", "",
           "| Corpus | Method | Setup | Topics found | Top-3 topics | Feature selection | Folder |",
           "|---|---|---|---|---|---|---|"]
    rows = []
    for summary in models_root.rglob("summary.csv"):
        d = summary.parent
        rel = d.relative_to(models_root).parts
        if "feat_select" in rel or len(rel) < 3:
            continue
        corpus, method, name = rel[0], rel[1], rel[-1]
        embedder = ""
        if method == "multilingual_embeddings":
            embedder = re.split(r"_min\d+", name)[0]
        setup = parse_setup(name, embedder)
        label = (f"{embedder}: " if embedder else "") + setup_label(setup)
        fs = "yes" if (d / "feat_select").is_dir() else ""
        rows.append(((corpus, method, embedder, setup_key(setup)),
                     f"| {corpus} | {method} | {label} | {count_topics(d)} | {fmt_top3(d)} | {fs} | "
                     f"`models/{'/'.join(rel)}` |"))
    out += [r for _, r in sorted(rows)]
    out.append("")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("experiments_dir", nargs="?",
                   default=Path(__file__).resolve().parent.parent,
                   help="Path to the experiments folder (default: parent of this script's folder).")
    p.add_argument("-o", "--output", help="Output file (default: <experiments_dir>/README.md).")
    args = p.parse_args()

    exp = Path(args.experiments_dir)
    output = Path(args.output) if args.output else exp / "README.md"

    lines = ["# Experiments overview", "",
             "_Generated by `scripts/make_experiments_readme.py`; do not edit by hand._", ""]
    cls_root = exp / "classification_results"
    if cls_root.is_dir():
        lines += classification_section(collect_classification(cls_root), cls_root.name)
    #if (exp / "models").is_dir():
    #    lines += models_section(exp / "models")

    output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
