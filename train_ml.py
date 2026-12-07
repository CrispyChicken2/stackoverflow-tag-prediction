"""Machine learning model: TF-IDF on words + Logistic Regression.

Model selection uses the validation set only; the test set is scored once, by the chosen model.
"""

import json

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from data import ROOT, load_splits
from metrics import evaluate
from tokenization import tokenize

MODEL_PATH = ROOT / "models" / "stackoverflow_tfidf_logreg_Oscar_Hunaut.joblib"
RESULTS_PATH = ROOT / "results" / "ml_results.json"


def make_pipeline(classifier, keep_symbols=True):
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=1,
        tokenizer=tokenize if keep_symbols else None,
        token_pattern=None if keep_symbols else r"(?u)\b\w\w+\b",
        lowercase=not keep_symbols,
    )
    return Pipeline([("tfidf", vectorizer), ("clf", classifier)])


def scores_of(pipeline, titles):
    """Class scores, columns in the order of pipeline.classes_ (sorted tag names)."""
    if hasattr(pipeline, "predict_proba"):
        return pipeline.predict_proba(titles)
    return pipeline.decision_function(titles)


def main():
    train, val, test, classes = load_splits()
    candidates = {}
    for c in [1, 3, 10, 30, 100]:
        candidates[f"logreg C={c}"] = make_pipeline(LogisticRegression(C=c, max_iter=2000))
    for c in [0.1, 0.3, 1, 3]:
        candidates[f"linear_svm C={c}"] = make_pipeline(LinearSVC(C=c))
    for a in [0.01, 0.03, 0.1, 0.3]:
        candidates[f"naive_bayes alpha={a}"] = make_pipeline(MultinomialNB(alpha=a))

    validation = {}
    for name, pipeline in candidates.items():
        pipeline.fit(train["title"], train["tag"])
        validation[name] = evaluate(val["tag"], scores_of(pipeline, val["title"]), classes)
        print(f"{name:24s} val macro-F1 {validation[name]['macro_f1']:.3f}  acc {validation[name]['accuracy']:.3f}")

    # The submitted model is Logistic Regression (probabilities for top-3); C chosen on validation macro-F1.
    best_name = max((n for n in validation if n.startswith("logreg")), key=lambda n: validation[n]["macro_f1"])
    best_c = float(best_name.split("=")[1])
    print(f"chosen: {best_name}")

    # Ablation: same model, default scikit-learn tokenization (drops '#', '+', leading '.').
    default_tok = make_pipeline(LogisticRegression(C=best_c, max_iter=2000), keep_symbols=False)
    default_tok.fit(train["title"], train["tag"])
    validation[f"{best_name}, default tokenization"] = evaluate(
        val["tag"], scores_of(default_tok, val["title"]), classes
    )

    final = candidates[best_name]
    assert list(final.classes_) == classes
    test_metrics = evaluate(test["tag"], scores_of(final, test["title"]), classes)
    print("test:", {k: round(v, 3) for k, v in test_metrics.items()})

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(final, MODEL_PATH)
    RESULTS_PATH.parent.mkdir(exist_ok=True)
    RESULTS_PATH.write_text(
        json.dumps({"chosen": best_name, "validation": validation, "test": test_metrics}, indent=2)
    )
    print(f"saved {MODEL_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
