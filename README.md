# Stack Overflow tag prediction

Oscar Hunaut. NLP models project.

Given the **title** of a Stack Overflow question, predict its **primary tag** (the first tag of the post, e.g. `c#`,
`php`, `jquery`). Two models are delivered:

| | Model | File |
|:--|:--|:--|
| Machine learning | TF-IDF (words and word pairs) + Logistic Regression | `models/stackoverflow_tfidf_logreg_Oscar_Hunaut.joblib` (4 MB, in the repo) |
| Deep learning | `bert-base-uncased` fine-tuned | `models/stackoverflow_bert_Oscar_Hunaut/` (419 MB, see [Download the BERT model](#download-the-bert-model)) |

Terms are defined in [GLOSSARY.md](GLOSSARY.md).

## Data

`stackoverflow_posts.csv`: one row per (post, tag) pair, 4,609 posts and 681 tags. Only the title is available.

- Each post is labelled with its primary tag (`tag_position == 0`).
- Only tags that are the primary tag of at least 30 posts are kept: **25 classes, 3,465 posts**.
- Stratified split, seed 42, identical for both models: **2,772 train / 346 validation / 347 test**.
- Hyperparameters are chosen on the validation set. The test set is scored once per model.

## Results (test set, 347 posts)

| Model | Accuracy | Macro-F1 | Top-3 accuracy |
|:--|--:|--:|--:|
| TF-IDF + Logistic Regression (C=100) | 0.539 | 0.510 | 0.729 |
| BERT fine-tuned (10 epochs) | **0.582** | **0.549** | **0.767** |

- BERT is about 4 points better on every metric. With only 347 test posts, one post is 0.3 points, so the gap is
  real but modest; a difference of 1 to 2 points would not be meaningful.
- Scores look low because the task is hard: titles are about 47 characters, and many tags overlap (`c#` / `.net` /
  `asp.net`, `javascript` / `jquery`, `iphone` / `objective-c`). Top-3 accuracy shows the right tag is usually close.
- The full validation comparison is in `results/ml_results.json` (Logistic Regression, linear SVM, Naive Bayes) and
  `results/bert_results.json` (one line per epoch).

**Tokenization matters for the ML model.** The scikit-learn default tokenizer turns `c#` and `c++` into `c` and drops
the dot of `.net`. A custom tokenizer that keeps those symbols (`tokenization.py`) raises validation accuracy from
0.491 to 0.526 (macro-F1 0.511 → 0.535). BERT's own tokenizer already keeps them.

## Install

Python 3.11. From the project root:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Download the BERT model

The BERT weights are too large for git. Download `stackoverflow_bert_Oscar_Hunaut.zip` from the
[v1.0 release](https://github.com/CrispyChicken2/stackoverflow-tag-prediction/releases/tag/v1.0) and unzip it into
`models/`, so that `models/stackoverflow_bert_Oscar_Hunaut/config.json` exists. Or retrain it (below).

## Use

```bash
python predict.py ml   "How do I parse JSON in C#?"
python predict.py bert "How do I parse JSON in C#?" "jQuery click event not firing"
```

Prints the three most likely tags with their probabilities.

## Retrain

```bash
python train_ml.py     # a few seconds to a minute on CPU; writes the .joblib and results/ml_results.json
python train_bert.py   # a few minutes on a GPU (much slower on CPU); writes the model folder and results/bert_results.json
```

## Files

| File | Content |
|:--|:--|
| `data.py` | loading, class filtering and the train / validation / test split shared by both models |
| `tokenization.py` | word tokenizer of the TF-IDF model |
| `metrics.py` | accuracy, macro-F1, top-3 accuracy |
| `train_ml.py`, `train_bert.py` | training, model selection on validation, test evaluation, saving |
| `predict.py` | predicts with either saved model |
| `results/` | validation and test metrics (JSON) |
