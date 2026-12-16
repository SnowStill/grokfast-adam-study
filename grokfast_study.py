"""Matched Adam and Grokfast-EMA study using the official modular multiplication loop."""
import argparse
import csv
import itertools
import json
import math
import multiprocessing as mp
import os
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path
from statistics import mean, median, stdev

import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
REPO = ROOT / "grokfast"
OUT = ROOT / "h1-results"

CAP = 100_000
WORKERS = 4
TUNE = (0, 1, 2)
TEST = (3, 4, 5, 6, 7)
LEARNING_RATES = (0.0001, 0.0003, 0.001, 0.003)
WEIGHT_DECAYS = (0.0, 0.0005, 0.001, 0.002, 0.005, 0.01)
GRID = list(itertools.product(LEARNING_RATES, WEIGHT_DECAYS))
PUBLISHED = {"adam": (0.001, 0.0), "ema": (0.001, 0.005)}


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False))
    temp.replace(path)


def table(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def train(folder, args):
    # Time completed epochs, including validation and the official periodic plots.
    os.environ["MPLBACKEND"] = "Agg"
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    import main as official
    import torch

    elapsed = []
    progress = official.tqdm

    def timed_epochs(epochs):
        for epoch in progress(epochs, desc=folder.name, mininterval=10,
                              disable=mp.parent_process() is not None):
            yield epoch
            elapsed.append(time.perf_counter() - start)

    previous = Path.cwd()
    (folder / "results").mkdir(exist_ok=True)
    os.chdir(folder)
    official.tqdm = timed_epochs
    try:
        start = time.perf_counter()
        # The official script prints the whole model. tqdm uses stderr.
        with open(os.devnull, "w") as quiet, redirect_stdout(quiet):
            official.main(args)
        duration = time.perf_counter() - start
    finally:
        official.tqdm = progress
        os.chdir(previous)
    data = torch.load(folder / "results/res_run.pt", map_location="cpu", weights_only=True)
    fields = ("its", "train_acc", "val_acc", "train_loss", "val_loss")
    curves = []
    for index, seconds in enumerate(elapsed):
        row = {key: data[key][index] for key in fields}
        curves.append(dict(row, seconds=seconds))
    if curves[-1]["its"] != CAP:
        raise ValueError("Incomplete training history")
    table(folder / "curve.csv", curves)
    return curves, duration


def run(method, pair, seed):
    lr, wd = pair
    name = f"{method}_lr{lr}_wd{wd}_s{seed}"
    folder = OUT / name
    summary = folder / "summary.json"
    if summary.exists():
        return json.loads(summary.read_text())
    folder.mkdir(exist_ok=True)
    args = argparse.Namespace(label="run", p=97, batch_size=512, seed=seed, budget=CAP,
                              optimizer="Adam", beta1=0.9, beta2=0.98, lr=lr, weight_decay=wd,
                              filter="ema" if method == "ema" else "none", alpha=0.98,
                              lamb=2.0, two_stage=False, save_weights=False)
    curves, duration = train(folder, args)
    train_hit = next((r["its"] for r in curves if r["train_acc"] >= .95), None)
    hit = next((r for r in curves if r["val_acc"] >= .95), None)
    loss = curves[-1]["val_loss"]
    row = dict(run=name, method=method, lr=lr, wd=wd, seed=seed, reached=int(bool(hit)),
               t95=hit["its"] if hit else None, train95=train_hit,
               delay=hit["its"]-train_hit if hit and train_hit else None,
               first95_seconds=hit["seconds"] if hit else None, full_seconds=duration,
               terminal_loss=loss if math.isfinite(loss) else None,
               terminal_accuracy=curves[-1]["val_acc"])
    save(summary, row)
    return row


def plot(rows, filename):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for row in rows:
        data = np.genfromtxt(OUT / row["run"] / "curve.csv", delimiter=",", names=True)
        label = row.get("condition", row["method"])
        for axis, metric in zip(axes, ("acc", "loss")):
            line, = axis.plot(data["its"], data["val_" + metric], label=label + " validation")
            axis.plot(data["its"], data["train_" + metric], "--", color=line.get_color(),
                      alpha=.7, label=label + " train")
    axes[0].axhline(.95, color="grey", linestyle=":")
    axes[0].set_ylabel("Accuracy")
    axes[1].set_ylabel("Cross-entropy loss")
    for axis in axes:
        axis.set(xscale="log", xlabel="Optimizer updates")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=8)
    fig.tight_layout(rect=(0, .19, 1, 1))
    fig.savefig(OUT / filename, dpi=160)
    plt.close(fig)


def reproduce():
    metadata = OUT / "environment.json"
    if not metadata.exists():
        import torch
        save(metadata, dict(python=sys.version, torch=torch.__version__,
                            cuda=torch.version.cuda, numpy=np.__version__))
    rows = [run(method, pair, 0) for method, pair in PUBLISHED.items()]
    table(OUT / "reproduction.csv", rows)
    plot(rows, "figure8a.png")


def rank(row):
    loss = row["mean_terminal_loss"]
    return (-row["successes"], row["median_t95"] or math.inf, math.inf if loss is None else loss)


def tuning_trial(job):
    pair, method, seed = job
    return job, run(method, pair, seed)


def tune():
    jobs = list(itertools.product(GRID, PUBLISHED, TUNE))
    completed = {}
    # Spawn gives each worker its own CUDA state. Only the parent writes shared CSVs.
    with mp.get_context("spawn").Pool(WORKERS) as pool:
        results = pool.imap_unordered(tuning_trial, jobs)
        for job, row in tqdm(results, total=len(jobs), desc="Tuning", unit="trial"):
            completed[job] = row
            table(OUT / "tuning_runs.csv", [completed[j] for j in jobs if j in completed])

    # Use grid order for deterministic tie-breaking regardless of completion order.
    scores = []
    for pair in GRID:
        for method in PUBLISHED:
            rows = [completed[pair, method, seed] for seed in TUNE]
            hits = sorted(r["t95"] for r in rows if r["reached"])
            losses = [r["terminal_loss"] for r in rows]
            # A censored seed sorts after every observed crossing.
            middle = len(rows) // 2
            scores.append(dict(method=method, lr=pair[0], wd=pair[1], successes=len(hits),
                               median_t95=hits[middle] if len(hits) > middle else None,
                               mean_terminal_loss=mean(losses) if None not in losses else None))
    table(OUT / "tuning_scores.csv", scores)
    winners = {}
    for method in PUBLISHED:
        best = min((r for r in scores if r["method"] == method), key=rank)
        winners[method] = [best["lr"], best["wd"]]
    save(OUT / "winners.json", winners)


def report(trials, seeds):
    pairs, stats = [], []
    gaps = {}
    times = {(r["condition"], r["seed"]): r["t95"] for r in trials}
    for tag, left, right in (("published", "published_adam", "published_ema"),
                             ("tuned", "tuned_adam", "tuned_ema"),
                             ("matched", "matched_adam", "tuned_ema")):
        valid = []
        for seed in seeds:
            a = times[left, seed]
            e = times[right, seed]
            complete = a is not None and e is not None
            if complete:
                valid.append((a, e))
            pairs.append(dict(comparison=tag, seed=seed, adam_t95=a, ema_t95=e,
                              gap=a-e if complete else None, speedup=a/e if complete else None))
        gap = median(a-e for a, e in valid) if len(valid) == len(seeds) else None
        gaps[tag] = gap
        for i, key in enumerate((left, right)):
            values = [p[i] for p in valid]
            stats.append(dict(comparison=tag, condition=key,
                              successes=sum(times[key, seed] is not None for seed in seeds),
                              complete_pairs=len(valid), mean_t95=mean(values) if values else None,
                              sample_sd=stdev(values) if len(values) > 1 else None,
                              median_gap=gap, median_speedup=median(a / e for a, e in valid) if valid else None))
    table(OUT / "paired.csv", pairs)
    table(OUT / "statistics.csv", stats)
    reduction = None
    if gaps["published"] is not None and gaps["published"] > 0 and gaps["tuned"] is not None:
        reduction = 1 - gaps["tuned"] / gaps["published"]
    result = dict(median_gaps=gaps, fraction_closed=reduction,
                  over_half=reduction > .5 if reduction is not None else None)
    save(OUT / "gap.json", result)


def evaluate():
    winners = json.loads((OUT / "winners.json").read_text())
    trials = []
    for seed in TEST:
        rows = []
        for tag, settings in (("published", PUBLISHED), ("tuned", winners)):
            for method, pair in settings.items():
                rows.append(dict(condition=f"{tag}_{method}", **run(method, pair, seed)))
        rows.append(dict(condition="matched_adam", **run("adam", winners["ema"], seed)))
        trials.extend(rows)
        table(OUT / "evaluation_runs.csv", trials)
        plot(rows, f"seed_{seed}.png")
    report(trials, TEST)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["reproduce", "tune", "evaluate"])
    stage = parser.parse_args().stage
    OUT.mkdir(exist_ok=True)
    if stage == "reproduce":
        reproduce()
    elif stage == "tune":
        tune()
    else:
        if not (OUT / "winners.json").exists():
            parser.error("Finish tune before evaluating.")
        evaluate()
