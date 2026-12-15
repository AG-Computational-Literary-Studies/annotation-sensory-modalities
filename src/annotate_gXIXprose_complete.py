# %%
"""
Annotate gXIXprose_complete.csv with the best classifier per modality (resumable).

Expects the final models that were saved by modalites_classifier_grid_search.py
in ./classifier_<category> (one folder per category).

Input : gXIXprose_complete.csv  (columns: sentence_id, sentence)
Output: gXIXprose_complete_annotated.csv
        - sentence_id, sentence
        - <category>        : predicted label (0/1)
        - <category>_prob   : probability of the positive class

Resuming: the corpus is processed in chunks. Every finished chunk is written
atomically to ./annotation_checkpoints_cs<CHUNK_SIZE>/. If the script is
interrupted, simply start it again: finished chunks are skipped, and a category
that is already complete does not even load its model.
Delete the checkpoint folder to start from scratch.
"""
import gc
import json
import os
import shutil

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


# %%
# ------------------------------------------------------------------ config
CATEGORIES = ["visual", "haptic", "auditory"]

INPUT_PATH = "_data/sentences_to_annotate.csv"             # full corpus
OUTPUT_PATH = "_data/gXIXprose_complete_annotated.csv"  # the input file is never overwritten

MODEL_DIR_TEMPLATE = "./classifier_{category}"    # same as FINAL_MODEL_DIR in the training script
FINAL_FILE_TEMPLATE = "final_result_{category}_sunset_v2.json"  # only used for logging

MAX_LENGTH = 128    # must match the training script
BATCH_SIZE = 64
CHUNK_SIZE = 20000  # sentences per checkpoint; smaller = less work lost on a crash
SAVE_PROBS = True   # also store the positive-class probability per category
CLEANUP_CHECKPOINTS = False  # set True to delete the checkpoints after a successful run

# The chunk size is part of the folder name, so changing CHUNK_SIZE
# can never mix up chunks that were cut differently.
CHECKPOINT_DIR = f"annotation_checkpoints_cs{CHUNK_SIZE}"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)


# %%
# ------------------------------------------------------------------ data
df = pd.read_csv(INPUT_PATH)

missing = {"sentence_id", "sentence"} - set(df.columns)
if missing:
    raise ValueError(f"Missing columns in {INPUT_PATH}: {missing}")

df = df[["sentence_id", "sentence"]].copy()
# Keep every row (so sentence_ids stay complete); empty/NaN sentences are predicted as ""
texts = df["sentence"].fillna("").astype(str).tolist()
n_total = len(texts)
chunk_starts = list(range(0, n_total, CHUNK_SIZE))
print(f"{n_total} sentences, {len(chunk_starts)} chunks of up to {CHUNK_SIZE}")


# %%
def chunk_path(category, start):
    return os.path.join(CHECKPOINT_DIR, f"{category}_{start:010d}.csv")


def category_is_complete(category):
    return all(os.path.exists(chunk_path(category, s)) for s in chunk_starts)


def write_chunk_atomic(frame, path):
    """Write to a temp file first, then rename. A crash while writing can
    therefore never leave a half-written chunk that looks finished."""
    tmp = path + ".tmp"
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


def predict(batch_texts, model, tokenizer, batch_size=BATCH_SIZE):
    """Return (predicted labels, positive-class probabilities) in the original order.

    Sentences are sorted by length so batches need little padding (faster),
    and the original order is restored afterwards.
    """
    order = np.argsort([len(t) for t in batch_texts])
    preds = np.zeros(len(batch_texts), dtype=int)
    probs = np.zeros(len(batch_texts), dtype=float)

    with torch.no_grad():
        for start in range(0, len(batch_texts), batch_size):
            idx = order[start:start + batch_size]
            batch = tokenizer(
                [batch_texts[i] for i in idx],
                truncation=True,
                padding=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            ).to(device)

            logits = model(**batch).logits
            p = torch.softmax(logits.float(), dim=-1)

            preds[idx] = logits.argmax(dim=-1).cpu().numpy()
            probs[idx] = p[:, 1].cpu().numpy()

    return preds, probs


# %%
# ------------------------------------------------------------------ annotate (chunk-wise, resumable)
for category in CATEGORIES:
    if category_is_complete(category):
        print(f"\n=== {category} === already complete, skipping")
        continue

    model_dir = MODEL_DIR_TEMPLATE.format(category=category)
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(
            f"No saved model for '{category}' in {model_dir}. "
            f"Run the grid-search script with CATEGORY = '{category}' first."
        )

    # Log which model/config this classifier is (if the result file exists)
    final_file = FINAL_FILE_TEMPLATE.format(category=category)
    if os.path.exists(final_file):
        with open(final_file, "r") as f:
            info = json.load(f)
        test_f1 = (info.get("test_results") or {}).get("eval_f1")
        print(f"\n=== {category} === model: {info['model']} | "
              f"params: {info['params']} | test F1: {test_f1}")
    else:
        print(f"\n=== {category} === (no {final_file} found, loading {model_dir})")

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    model.eval()

    for i, start in enumerate(chunk_starts, start=1):
        path = chunk_path(category, start)
        if os.path.exists(path):
            continue  # finished in an earlier run

        end = min(start + CHUNK_SIZE, n_total)
        preds, probs = predict(texts[start:end], model, tokenizer)

        chunk = pd.DataFrame({
            "sentence_id": df["sentence_id"].iloc[start:end].values,
            category: preds,
        })
        if SAVE_PROBS:
            chunk[f"{category}_prob"] = probs.round(4)

        write_chunk_atomic(chunk, path)
        print(f"  {category}: chunk {i}/{len(chunk_starts)} done ({end}/{n_total})")

    # free GPU memory before the next model is loaded
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()


# %%
# ------------------------------------------------------------------ assemble final file
result = df.copy()

for category in CATEGORIES:
    parts = [pd.read_csv(chunk_path(category, s)) for s in chunk_starts]
    cat_df = pd.concat(parts, ignore_index=True)

    # Safety checks: the checkpoints must belong to exactly this input file
    if len(cat_df) != n_total:
        raise RuntimeError(
            f"{category}: {len(cat_df)} checkpoint rows, expected {n_total}. "
            f"Delete {CHECKPOINT_DIR} and start again."
        )
    if not (cat_df["sentence_id"].values == df["sentence_id"].values).all():
        raise RuntimeError(
            f"{category}: sentence_ids in the checkpoints do not match {INPUT_PATH} "
            f"(input file changed?). Delete {CHECKPOINT_DIR} and start again."
        )

    result[category] = cat_df[category].values
    if SAVE_PROBS:
        result[f"{category}_prob"] = cat_df[f"{category}_prob"].values

    print(f"{category}: {int(result[category].sum())} positives "
          f"({result[category].mean() * 100:.1f}%)")

result.to_csv(OUTPUT_PATH, index=False)
print("\nSaved:", OUTPUT_PATH)
print(result.head())

if CLEANUP_CHECKPOINTS:
    shutil.rmtree(CHECKPOINT_DIR, ignore_errors=True)
    print("Checkpoints deleted.")
