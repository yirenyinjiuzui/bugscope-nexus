# BugScope Nexus

**Which Java commits should a reviewer inspect first?** I built a bilingual review tool for my undergraduate capstone. This portfolio edition pairs a runnable FastAPI and Streamlit demo with an analysis of three separate JDT evaluation runs.

[Open the live replay](https://yirenyinjiuzui.github.io/bugscope-nexus/) · [Run locally](#run-the-demo) · [Study results](#if-you-can-review-one-commit-in-four) · [Check the numbers](#check-the-numbers) · [Local inference](#local-inference)

![English review screen with a fictional Java change, recorded model output and four change indicators](preview.png)

## Try the browser replay

Start with the **JDT study**. Compare the top 164 commits with a random sample, then switch between seeds. In **Review a change**, pick one of three fictional Java changes. Edit the commit message or diff to see the four input features update. The recorded score appears only for an exact match. The browser runs no model and sends no code to a server.

**Saved** keeps reviews in this tab until you reload. You can export them as CSV. To use the bilingual replay offline, [download the ZIP](https://codeload.github.com/yirenyinjiuzui/bugscope-nexus/zip/refs/heads/main), extract it and open `explore.html`.

## Run the demo

Use Python 3.11–3.13 in a fresh virtual environment. The examples run without a model download. From the repository root, start the API in one terminal.

```sh
python -m pip install -r requirements.txt
python main.py
```

From a second terminal in the same environment, start the client.

```sh
python -m streamlit run app.py
```

Open [the local app](http://127.0.0.1:8501). Choose English or Chinese, select **Inventory total**, save the review and export the CSV under **Saved reviews**. Edit the commit message to see how the app behaves when there is no matching stored result.

### What the score means

- **Recorded output** — The three examples are fictional. I ran each through the local web checkpoint and saved its raw sigmoid output in [examples.json](examples.json). Replay requires an exact match on both message and diff.
- **Features only** — If you edit either field without loading weights, the app reports added lines, deleted lines, changed files and a fix-keyword flag. It withholds the score and disables saving.
- **Local inference** — With a compatible checkpoint the app scores the new input. The score is uncalibrated. It cannot establish that a change contains a defect.

This edition displays the raw model output. I left out the prototype’s rule-based adjustments and derived baseline comparisons. The Java examples are smoke tests for the application, separate from the benchmark below.

## If you can review one commit in four

I ranked 656 JDT test commits by predicted risk in each of three runs. In the top 164, **71.7% carried defect labels** on average. Across the full test set, the share was **50.6%**. At the same review budget, that works out to about **118 labelled commits** in the top group versus **83 expected** in a random sample of 164.

![Mean defect-label share, highest to lowest risk: 71.7%, 54.7%, 46.1%, 29.9%. Overall 50.6%.](result.svg)

These are the proportions of commits with defect labels in each group. The evaluation did not measure time saved or bugs prevented in production.

## What I measured

| Seed | F1 | ROC-AUC | Labelled in top 164 |
| ---: | ---: | ---: | ---: |
| 42 | 0.693 | 0.706 | 123 |
| 88 | 0.629 | 0.669 | 111 |
| 1234 | 0.587 | 0.668 | 119 |
| **Mean** | **0.637** | **0.681** | **117.7** |

For each run I used a 0.5 threshold for F1 and continuous scores for ROC-AUC and ranking. The three runs share the same test set of 656 commits, including 332 with defect labels. I averaged the metrics across runs.

## Two experiments and a demo

- **JDT** — The offline model combined the commit message and code changes through cross-attention, then added 14 change metrics. The table above describes this experiment. It does not isolate how much the 14 features contributed.
- **JIT-Defect4J** — I also fine-tuned CodeBERT on a dataset of 27,319 commits from 21 projects. The JDT scores above do not describe that experiment.
- **Web demo** — The local demo calculates four metrics on demand and supplies defaults for the remaining ten. It illustrates the review workflow. Reproducing the offline evaluation requires the full features.

## Check the numbers

Run `python verify.py` for a standard-library check of [summary.csv](summary.csv). The script calculates F1 and the top-quarter label share from aggregate counts, and averages the recorded ROC-AUC values.

```text
Mean F1 0.637 | Mean ROC-AUC 0.681
Top quarter 71.7% | Overall 50.6%
```

With private predictions, run `python verify.py run1.csv run2.csv run3.csv`. Supply one CSV per run with a binary `label` and a `pred` score from 0 to 1. The script recomputes each ROC-AUC using half credit for ties. For ranking, it preserves input order at equal scores. Raw prediction files are excluded.

## Local inference

This optional mode is for an existing compatible checkpoint. Install `requirements-model.txt` and set `BUGSCOPE_WEIGHTS` to the local web checkpoint before starting the API. Set `BUGSCOPE_TOKENIZER` to a local CodeBERT tokenizer and config directory, or use the existing cached `microsoft/codebert-base` files. The loader only reads local files. Use trusted weights.

The [adapter](model.py) expects a PyTorch checkpoint with a `model_state_dict`, a 50,267-entry RoBERTa embedding table, a 14-to-768 feature projection and a 1,536-to-1 output layer. It concatenates the text representation with the projected features. The cross-attention model used for the offline JDT experiment is different. This repository does not distribute weights, third-party model code, course submissions or training data.

## API and tests

| Method | Route | What it does |
| --- | --- | --- |
| POST | `/api/predict` | Returns the four input features, score source and optional score. |
| POST | `/api/history/add` | Re-evaluates the input and saves a scored review. |
| GET | `/api/history/all` | Lists reviews, newest first. |
| GET | `/api/history/export` | Exports review history as CSV. |

Both POST requests accept a JSON object with `commit_message` and `code_diff`. The local SQLite file stores a sample label, timestamp, score and source. It omits the message and diff. Run both services on loopback. They have no authentication.

Run `python -m unittest -v test_bugscope` for replay, edited input, history, CSV export and evaluation checks. The tests use a temporary database.
