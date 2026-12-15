# %%
import gc
import itertools
import json
import os
import shutil
import tempfile
import math

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)


# %%
print(torch.cuda.is_available())


# %% [markdown]
# ### gXIXprose Classifier – hyperparameter search
#
# Workflow:
# 1. Grid search (validation F1 only, the test set is NOT touched)
# 2. Re-run the top-k configurations with several seeds to average out noise
# 3. Retrain the best configuration, save it, evaluate on the test set exactly once


# %%
# ------------------------------------------------------------------ config
CATEGORY = "haptic"
DATA_PATH = "gXIXprose_annotations/synthetic_annotation_set_annotated.csv"
TEST_PATH = "classification_test_set_final.csv"

SPLIT_SEED = 42            # seed for the train/val/test split (keep fixed)
SEED = 42                  # training seed used in the grid search
CONFIRM_SEEDS = [1, 2, 3]  # extra seeds for the top-k confirmation step
TOP_K = 3                  # number of best grid configs to re-run with extra seeds

NUM_EPOCHS = 10            # upper bound, early stopping ends runs sooner
EARLY_STOPPING_PATIENCE = 2
MAX_LENGTH = 128

MODEL_IDS = [
    "LSX-UniWue/ModernGBERT_134M",
    "severinsimmler/literary-german-bert",
]

# Per-model grids. The best ModernGBERT config in the first run sat at the
# upper edge of the learning-rate range, so 8e-5 is added for that model.
PARAM_GRIDS = {
    "LSX-UniWue/ModernGBERT_134M": {
        "learning_rate": [2e-5, 3e-5, 5e-5, 8e-5],
        "per_device_train_batch_size": [8, 16],
        "weight_decay": [0.01, 0.05],
        "warmup_ratio": [0.0, 0.1],
    },
    "severinsimmler/literary-german-bert": {
        "learning_rate": [2e-5, 3e-5, 5e-5],
        "per_device_train_batch_size": [8, 16],
        "weight_decay": [0.01, 0.05],
        "warmup_ratio": [0.0, 0.1],
    },
}
PARAM_KEYS = ["learning_rate", "per_device_train_batch_size", "weight_decay", "warmup_ratio"]

# New file names (v2): the old results were produced with the default of
# 3 epochs and must not be mixed with the new runs.
RESULTS_FILE = f"output/hyperparameter_results_{CATEGORY}.json"
CONFIRM_FILE = f"output/hyperparameter_confirmation_{CATEGORY}.json"
FINAL_FILE = f"output/final_result_{CATEGORY}.json"
FINAL_MODEL_DIR = f"./classifier_{CATEGORY}"


# %%
# Only tokenizers are loaded here. A fresh model is created for every run,
# so keeping pre-loaded models around would only waste memory.
tokenizers = {}
for model_id in MODEL_IDS:
    print(model_id)
    tokenizers[model_id] = AutoTokenizer.from_pretrained(model_id)


# %%
df = pd.read_csv(DATA_PATH)
df = df[["sentence", CATEGORY]]
df = df.rename(columns={CATEGORY: "LABEL", "sentence": "SENTENCE"})
df = df.dropna(subset=["SENTENCE", "LABEL"]).reset_index(drop=True)

# dropna does not change the dtype: the column is still float64 after it
df["LABEL"] = df["LABEL"].astype(int)


# %%
# 64% train / 16% validation / 20% test, stratified
df_trainval, df_test = train_test_split(
    df, test_size=0.2, random_state=SPLIT_SEED, stratify=df["LABEL"]
)
df_train, df_val = train_test_split(
    df_trainval, test_size=0.2, random_state=SPLIT_SEED, stratify=df_trainval["LABEL"]
)
print(len(df_train), len(df_val), len(df_test))
print("positives (train/val/test):",
      df_train["LABEL"].sum(), df_val["LABEL"].sum(), df_test["LABEL"].sum())


# %%
# Class weights are computed from the training labels only:
# weight = total_samples / (num_classes * count_per_class)
train_labels = np.array(df_train["LABEL"].to_list())
counts = np.bincount(train_labels)
num_classes = 2
class_weights = len(train_labels) / (num_classes * counts)
print("class weights:", class_weights)


# %%
class SentenceDataset(torch.utils.data.Dataset):

    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)


def create_dataset(df_split, tokenizer):
    encodings = tokenizer(
        df_split["SENTENCE"].tolist(),
        truncation=True,
        padding=True,
        max_length=MAX_LENGTH,
    )
    return SentenceDataset(encodings, df_split["LABEL"].tolist())


# Tokenize once per model (not once per run)
datasets_by_model = {
    model_id: {
        "train": create_dataset(df_train, tokenizers[model_id]),
        "val": create_dataset(df_val, tokenizers[model_id]),
        "test": create_dataset(df_test, tokenizers[model_id]),
    }
    for model_id in MODEL_IDS
}


# %%
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)

    # zero_division=0 avoids warnings when a model predicts no positives
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="binary", zero_division=0
    )
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1,
        "precision": precision,
        "recall": recall,
    }


# %%
class WeightedTrainer(Trainer):
    """Trainer with a class-weighted cross-entropy loss."""

    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = torch.tensor(class_weights, dtype=torch.float32)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits

        loss_fct = torch.nn.CrossEntropyLoss(
            weight=self.class_weights.to(logits.device)
        )
        loss = loss_fct(logits, labels)

        return (loss, outputs) if return_outputs else loss


# %%
def train_and_evaluate(model_id, params, seed, save_dir=None, evaluate_test=False):
    """Train one configuration from scratch and return (val_results, test_results).

    - The seed is set BEFORE the model is created, because the new
      classification head is randomly initialised.
    - The test set is only evaluated when evaluate_test=True (final model only).
    - Checkpoints go to a temporary directory that is always deleted, and
      GPU memory is released afterwards.
    """
    datasets = datasets_by_model[model_id]
    run_dir = tempfile.mkdtemp(prefix="run_")
    model = None
    trainer = None

    try:
        set_seed(seed)

        model = AutoModelForSequenceClassification.from_pretrained(
            model_id,
            num_labels=2,
            ignore_mismatched_sizes=True,
        )

        # warmup_ratio was removed from TrainingArguments (transformers >= 5.2),
        # so the ratio is converted to an absolute number of warmup steps here
        steps_per_epoch = math.ceil(
            len(datasets["train"]) / params["per_device_train_batch_size"]
        )
        total_steps = steps_per_epoch * NUM_EPOCHS
        warmup_steps = int(params["warmup_ratio"] * total_steps)

        training_args = TrainingArguments(
            output_dir=run_dir,
            learning_rate=params["learning_rate"],
            per_device_train_batch_size=params["per_device_train_batch_size"],
            per_device_eval_batch_size=16,
            weight_decay=params["weight_decay"],
            warmup_steps=warmup_steps,
            num_train_epochs=NUM_EPOCHS,  # default is 3, which would make early stopping pointless
            seed=seed,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f1",   # Trainer prefixes this with "eval_"
            greater_is_better=True,
            save_total_limit=1,
            logging_steps=50,
            report_to="none",
        )

        trainer = WeightedTrainer(
            model=model,
            args=training_args,
            train_dataset=datasets["train"],
            eval_dataset=datasets["val"],
            compute_metrics=compute_metrics,
            class_weights=class_weights,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=EARLY_STOPPING_PATIENCE)],
        )

        trainer.train()  # the best epoch (by validation F1) is loaded at the end

        val_results = trainer.evaluate(datasets["val"])
        test_results = trainer.evaluate(datasets["test"]) if evaluate_test else None

        if save_dir is not None:
            trainer.save_model(save_dir)
            tokenizers[model_id].save_pretrained(save_dir)

        return val_results, test_results

    finally:
        del trainer, model
        gc.collect()
        torch.cuda.empty_cache()
        shutil.rmtree(run_dir, ignore_errors=True)


# %%
def load_json(path):
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return []


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=4)


def is_done(results, run_id):
    return any(all(r.get(k) == v for k, v in run_id.items()) for r in results)


def results_to_df(results):
    rows = []
    for r in results:
        val = r["validation_results"]
        rows.append({
            "model": r["model"],
            **{k: r[k] for k in PARAM_KEYS},
            "seed": r["seed"],
            "val_f1": val["eval_f1"],
            "val_precision": val["eval_precision"],
            "val_recall": val["eval_recall"],
        })
    return pd.DataFrame(rows)


def clean_params(row):
    """Cast values (e.g. from a DataFrame) to plain Python types."""
    return {
        "learning_rate": float(row["learning_rate"]),
        "per_device_train_batch_size": int(row["per_device_train_batch_size"]),
        "weight_decay": float(row["weight_decay"]),
        "warmup_ratio": float(row["warmup_ratio"]),
    }


# %% [markdown]
# #### Step 1: grid search
# Selection is based on **validation** F1 only. The test set is not evaluated here.
# Finished runs are skipped, so the cell can be re-run after an interruption.


# %%
def run_grid_search():
    results = load_json(RESULTS_FILE)

    for model_id in MODEL_IDS:
        print("\n======================")
        print("MODEL:", model_id)
        print("======================")

        grid = PARAM_GRIDS[model_id]
        combinations = [
            dict(zip(grid.keys(), values))
            for values in itertools.product(*grid.values())
        ]

        for params in combinations:
            run_id = {"model": model_id, **params, "seed": SEED}

            if is_done(results, run_id):
                print("Skipping:", run_id)
                continue

            print("\nSTARTING RUN")
            print(run_id)

            val_results, _ = train_and_evaluate(model_id, params, SEED)

            results.append({**run_id, "validation_results": val_results})
            save_json(results, RESULTS_FILE)  # save after every run

            print("FINISHED | val F1:", round(val_results["eval_f1"], 4))

    return results


# %%
results = run_grid_search()


# %%
# Overview of the grid search, sorted by validation F1
df_grid = results_to_df(load_json(RESULTS_FILE))
df_grid.sort_values("val_f1", ascending=False).head(15)


# %% [markdown]
# #### Step 2: confirm the top-k configurations with several seeds
# With roughly 80 positive validation examples, a single example already moves F1
# by about 0.01, so differences between neighbouring configs are mostly noise.
# The top-k configs are re-run with extra seeds and ranked by their **mean** validation F1.


# %%
def confirm_top_configs(k=TOP_K, seeds=CONFIRM_SEEDS):
    grid_results = load_json(RESULTS_FILE)
    confirm_results = load_json(CONFIRM_FILE)

    df_g = results_to_df(grid_results)
    top = (
        df_g.sort_values("val_f1", ascending=False)
        .head(k)[["model"] + PARAM_KEYS]
        .to_dict("records")
    )

    for cfg in top:
        model_id = cfg["model"]
        params = clean_params(cfg)

        for seed in seeds:
            run_id = {"model": model_id, **params, "seed": seed}

            if is_done(confirm_results, run_id):
                print("Skipping:", run_id)
                continue

            print("\nSTARTING CONFIRMATION RUN")
            print(run_id)

            val_results, _ = train_and_evaluate(model_id, params, seed)

            confirm_results.append({**run_id, "validation_results": val_results})
            save_json(confirm_results, CONFIRM_FILE)

            print("FINISHED | val F1:", round(val_results["eval_f1"], 4))

    # Combine the original grid run (SEED) with the confirmation runs
    top_keys = {(c["model"], *clean_params(c).values()) for c in top}
    relevant = [
        r for r in grid_results + confirm_results
        if (r["model"], *(r[k] for k in PARAM_KEYS)) in top_keys
    ]

    all_runs = results_to_df(relevant)
    summary = (
        all_runs.groupby(["model"] + PARAM_KEYS)["val_f1"]
        .agg(mean="mean", std="std", n_runs="count")
        .reset_index()
        .sort_values("mean", ascending=False)
        .reset_index(drop=True)
    )
    return summary


# %%
summary = confirm_top_configs()
summary


# %% [markdown]
# #### Step 3: retrain the best configuration (only if not saved yet)

# %%
if os.path.isdir(FINAL_MODEL_DIR) and os.path.exists(FINAL_FILE):
    print(f"{CATEGORY}: saved model found, skipping retraining")
else:
    best = summary.iloc[0]
    best_model_id = best["model"]
    best_params = clean_params(best)

    print("Best model:", best_model_id)
    print("Best params:", best_params)
    print(f"Mean val F1: {best['mean']:.4f} (std {best['std']:.4f}, n={int(best['n_runs'])})")

    val_results, test_results = train_and_evaluate(
        best_model_id, best_params, SEED,
        save_dir=FINAL_MODEL_DIR, evaluate_test=True,
    )

    save_json(
        {
            "model": best_model_id,
            "params": best_params,
            "seed": SEED,
            "validation_results": val_results,
            "test_results": test_results,
        },
        FINAL_FILE,
    )
    print("\nModel and tokenizer saved to:", FINAL_MODEL_DIR)


# %% [markdown]
# #### Step 4: evaluate all saved models on the test split and the external test set

# %%
import hashlib

device = "cuda" if torch.cuda.is_available() else "cpu"
df_synth_all = pd.read_csv(DATA_PATH)
df_ext_all = pd.read_csv(TEST_PATH)
rows = []

for category in ["visual", "auditory", "haptic"]:
    model_dir = f"./classifier_{category}"
    final_file = f"final_result_{category}.json"

    if not (os.path.isdir(model_dir) and os.path.exists(final_file)):
        print(f"[WARN] {category}: no saved model yet, skipped")
        continue

    model_id = load_json(final_file)["model"]
    model_name = "ModernGBERT" if "ModernGBERT" in model_id else model_id.split("/")[-1]

    # same split as in training (depends on the category because of stratify)
    d = df_synth_all[["sentence", category]].dropna().reset_index(drop=True)
    d[category] = d[category].astype(int)
    _, synth_test = train_test_split(
        d, test_size=0.2, random_state=SPLIT_SEED, stratify=d[category]
    )

    ext_test = df_ext_all[["sentence", category]].dropna().reset_index(drop=True)
    ext_test[category] = ext_test[category].astype(int)
    assert set(ext_test[category].unique()) <= {0, 1}, "Labels must be binary (0/1)"

    tokenizer_best = AutoTokenizer.from_pretrained(model_dir)
    model_best = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    model_best.eval()

    for dataset, data in {"synth": synth_test, "indep": ext_test}.items():
        texts = data["sentence"].astype(str).tolist()
        y_true = data[category].tolist()
        preds = []

        with torch.no_grad():
            for i in range(0, len(texts), 32):
                batch = tokenizer_best(
                    texts[i:i + 32], truncation=True, padding=True,
                    max_length=MAX_LENGTH, return_tensors="pt",
                ).to(device)
                preds.extend(model_best(**batch).logits.argmax(dim=-1).cpu().tolist())

        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, preds, average="binary", zero_division=0
        )

        print(f"\n===== {category} | {dataset} | {model_id} =====")
        print(f"Precision: {precision:.4f} | Recall: {recall:.4f} | F1: {f1:.4f}")
        print(confusion_matrix(y_true, preds))
        print(classification_report(y_true, preds, digits=4, zero_division=0))

        rows.append({
            "modality": category, "section": "bert", "model": model_name, "dataset": dataset,
            "p": precision, "r": recall, "f1": f1,
            "n": len(data), "n_pos": int(sum(y_true)),
            "fingerprint": hashlib.md5("\n".join(texts).encode("utf-8")).hexdigest()[:10],
        })

    del model_best
    gc.collect()
    torch.cuda.empty_cache()

results_bert = pd.DataFrame(rows)
results_bert.to_csv("results_bert.csv", index=False)
print(results_bert.drop(columns="fingerprint", errors="ignore").round(4).to_string(index=False))