# %% [markdown]
# # Baseline classifiers (TF-IDF + LR / linear SVM) for sensory modalities
# Train: LLM-annotated (synthetic) Kafka sentences
# Test:  human-annotated sentences (sunset + sample of Kafka)

# %%
# %%
# %%
import os
os.chdir("/Users/esitter/Documents/a05_personal/Latech_sensory/src")   # Pfad hier einfügen
print(os.getcwd())



import numpy as np
import pandas as pd
import hashlib
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

# %%
# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------
BASE = "../_data"
OUT_DIR = "../output"
PATH_TRAIN = f"{BASE}/synthetic_annotation_set_annotated.csv"
PATH_TEST = f"{BASE}/classification_test_set_final.csv"
PATH_OUT_PREDS = f"{BASE}/classification/baseline_test_preds.csv"
PATH_OUT_CSV = f"{OUT_DIR}/baseline_results_full.csv"

TEXT_COL = "sentence"
LABEL_COLS = ["visual", "auditory", "haptic"]   # olfactory excluded
N_FOLDS = 5           # stratified k-fold CV on the training set for the grid search
SEED = 42
SCORING = "f1"        # F1 of the positive class
N_BOOT = 1000

for d in (OUT_DIR, os.path.dirname(PATH_OUT_PREDS)):
    os.makedirs(d, exist_ok=True)




# %% [markdown]
# ## 1. Load data

# %%
train = pd.read_csv(PATH_TRAIN)
test = pd.read_csv(PATH_TEST)

# minimal label check
# label check: report only, no filtering
for name, df in {"train": train, "test": test}.items():
    print(f"--- {name} ({len(df)} rows) ---")
    for lab in LABEL_COLS:
        n_nan = df[lab].isna().sum()
        n_nonbin = (~df[lab].isna() & ~df[lab].isin([0, 1])).sum()
        if n_nan or n_nonbin:
            print(f"[WARN] {name}.{lab}: {n_nan} NaN, {n_nonbin} non-binary")
        else:
            print(f"[OK]   {name}.{lab}")

print(f"train: {len(train)} sentences | test: {len(test)} sentences")

# %% [markdown]
# ## 2. Grid search + evaluation

# %%
# ------------------------------------------------------------------
# Grids
# ------------------------------------------------------------------
tfidf_word = {
    "tfidf__analyzer": ["word"],
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "tfidf__min_df": [1, 2, 5],
    "tfidf__sublinear_tf": [True, False],
}
tfidf_char = {
    "tfidf__analyzer": ["char_wb"],
    "tfidf__ngram_range": [(2, 5)],
    "tfidf__min_df": [2, 5],
    "tfidf__sublinear_tf": [True],
}
clf_grid = {
    "clf__C": [0.01, 0.1, 1, 10, 100],
    "clf__class_weight": [None, "balanced"],
}
param_grid = [{**t, **clf_grid} for t in (tfidf_word, tfidf_char)]  # 140 candidates

models = {
    "logreg": LogisticRegression(max_iter=2000, solver="liblinear"),
    "svm": LinearSVC(max_iter=10000, random_state=SEED),
}


# %%
def bootstrap_f1_ci(y_true, y_pred, n_boot=N_BOOT, seed=SEED):
    """95% bootstrap CI for F1 (resampling test sentences)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        scores.append(f1_score(y_true[idx], y_pred[idx], zero_division=0))
    return np.percentile(scores, [2.5, 97.5])


def chance_baselines(p_train, p_test):
    """Reference F1 values for trivial classifiers."""
    always_pos = 2 * p_test / (1 + p_test)
    # coin flip: predicts positive with prob. 0.5 -> precision = p_test, recall = 0.5
    coin = 2 * p_test * 0.5 / (p_test + 0.5)
    # prior-matching random guesser: predicts positive with prob. p_train
    prior = 2 * p_test * p_train / (p_test + p_train)
    return always_pos, coin, prior


# %%

rows = []      # best baseline + dummies, input for 3_make_table.py
full = []      # all models, for your own overview
preds = []     # predictions of the best baseline, for paired comparison with BERT

def clean_single_label(df, label, name):
    """Drop rows where this label is NaN or not in {0, 1}."""
    n_before = len(df)
    df = df[df[label].isin([0, 1])]
    if n_before - len(df):
        print(f"[WARN] {name}.{label}: dropped {n_before - len(df)} of {n_before} rows")
    return df

for label in LABEL_COLS:
    # same split as in the BERT script
    d = train[[TEXT_COL, label]].dropna().reset_index(drop=True)
    d[label] = d[label].astype(int)
    trainval, synth_test = train_test_split(
        d, test_size=0.2, random_state=SEED, stratify=d[label]
    )
    trainval = clean_single_label(trainval, label, "trainval")
    eval_sets = {
        "synth": clean_single_label(synth_test, label, "synth test"),
        "indep": clean_single_label(test, label, "indep test"),
    }

    def make_row(section, model, dataset, p, r, f1):
        data = eval_sets[dataset]
        texts = data[TEXT_COL].astype(str)
        return {
            "modality": label, "section": section, "model": model, "dataset": dataset,
            "p": p, "r": r, "f1": f1,
            "n": len(data), "n_pos": int(data[label].sum()),
            "fingerprint": hashlib.md5("\n".join(texts).encode("utf-8")).hexdigest()[:10],
        }

    # dummies (analytical expected values)
    for dataset, data in eval_sets.items():
        pos = data[label].mean()
        rows.append(make_row("dummy", "Positive class", dataset, pos, 1.0, 2 * pos / (1 + pos)))
        rows.append(make_row("dummy", "Coin flip", dataset, pos, 0.5, pos / (pos + 0.5)))

    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    searches = {}

    for name, clf in models.items():
        gs = GridSearchCV(
            Pipeline([("tfidf", TfidfVectorizer(lowercase=True)), ("clf", clf)]),
            param_grid=param_grid, scoring=SCORING, cv=cv, n_jobs=-1, refit=True, verbose=1,
        )
        gs.fit(trainval[TEXT_COL].astype(str), trainval[label].astype(int))
        searches[name] = gs

    # best model is chosen by CV F1 only, never by test scores
    best_name = max(searches, key=lambda m: searches[m].best_score_)
    display_name = {"logreg": "LogReg", "svm": "Linear SVM"}[best_name]

    for name, gs in searches.items():
        for dataset, data in eval_sets.items():
            y_true = data[label].astype(int).to_numpy()
            y_pred = gs.predict(data[TEXT_COL].astype(str))
            p = precision_score(y_true, y_pred, zero_division=0)
            r = recall_score(y_true, y_pred)
            f1 = f1_score(y_true, y_pred)
            lo, hi = bootstrap_f1_ci(y_true, y_pred)

            full.append({
                "label": label, "model": name, "dataset": dataset, "is_best": name == best_name,
                "cv_f1": gs.best_score_, "p": p, "r": r, "f1": f1,
                "f1_ci_low": lo, "f1_ci_high": hi, "best_params": gs.best_params_,
            })

            if name == best_name:
                rows.append(make_row("baseline", display_name, dataset, p, r, f1))
                preds.append(pd.DataFrame({
                    "label": label, "model": name, "dataset": dataset,
                    "sentence": data[TEXT_COL].to_numpy(), "gold": y_true, "pred": y_pred,
                }))

# %%
results = pd.DataFrame(rows)
print(results.drop(columns="fingerprint").round(3).to_string(index=False))

results.to_csv(f"{OUT_DIR}/results_baseline.csv", index=False)
pd.DataFrame(full).to_csv(PATH_OUT_CSV, index=False)
pd.concat(preds, ignore_index=True).to_csv(PATH_OUT_PREDS, index=False)
