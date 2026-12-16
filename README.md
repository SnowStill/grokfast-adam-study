# Grokfast-EMA vs. tuned Adam

Does equal tuning of learning rate and weight decay change how quickly Adam and Grokfast-EMA reach 95% validation accuracy on modular multiplication?

This course research project uses the [official Grokfast implementation](https://github.com/ironjr/grokfast) by Lee et al. ([paper](https://arxiv.org/abs/2405.20233)). The study script runs the experiments, selects configurations, and summarizes paired comparisons.

## Results

Across five fresh seeds, tuned Adam reached 95% validation accuracy first on four seeds. Its median paired lead was 240 updates. At the same learning rate and weight decay as EMA, Adam took a median of 3,990 more updates. The published Adam configuration did not reach 95% within 100,000 updates on seed 7, so the prespecified percentage reduction in the gap remains inconclusive.

![Training and validation accuracy and loss for the published settings](results/figure8a.png)

## Run

Use Python 3.12 and a CUDA-capable GPU. Install a compatible CUDA build of [PyTorch](https://pytorch.org/get-started/locally/) first. The recorded software versions are in [environment.json](results/environment.json). From the project root, run the following commands. The pinned revision matches the local copies of main.py and grokfast.py.

```bash
git clone https://github.com/ironjr/grokfast.git grokfast
git -C grokfast checkout 93b2248e351d4bb9e4dda8ac32a6999b8970404b
python -m pip install -r requirements.txt
python grokfast_study.py reproduce
python grokfast_study.py tune
python grokfast_study.py evaluate
```

The data are generated during training. Tuning runs four workers and evaluates 24 configurations per method over seeds 0-2 (144 trials). Each run uses 100,000 updates. Evaluation uses the selected settings on seeds 3-7. The held-out half of the data serves as validation data. First crossing of 95% does not guarantee sustained accuracy.

New runs write to h1-results/. The archived [results](results/) contain the original CSVs, selected settings, paired comparisons and plots. Published and tuned EMA use the same configuration, so evaluation rows for those two conditions share runs.
