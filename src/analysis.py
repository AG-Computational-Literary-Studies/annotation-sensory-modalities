

# %%
import pandas as pd
import numpy as np

import os
import unicodedata

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import FuncFormatter

from tqdm import tqdm
from sklearn.metrics import cohen_kappa_score
from sklearn.metrics import precision_score, recall_score, f1_score

import olfactory_classifier as oc

from sentence_segmenter import sentence_tokenize

# %%
LENGTH_MINIMUM = 5

MODALITIES = ["visual", "haptic", "auditory", "olfactory"]

# %%
## 1. human agreement on development set

RENAME = {"olfaktorisch": "olfactory", "akustisch": "auditory", "visuell": "visual",
          "taktil": "haptic", "haptisch": "haptic", "ID": "id"}

def load_annotations(path):
    df = pd.read_excel(path).rename(columns=RENAME)
    df[MODALITIES] = df[MODALITIES].fillna(0)
    return df.drop_duplicates(subset="id").sort_values("id").reset_index(drop=True)

a = load_annotations("_data/annotations_a.xlsx")
b = load_annotations("_data/annotations_b.xlsx")

# nur Sätze vergleichen, die in beiden Dateien vorkommen
merged = a.merge(b, on="id", suffixes=("_a", "_b"))
print(f"Number of rows: {len(merged)}")

for m in MODALITIES:
    x, y = merged[f"{m}_a"], merged[f"{m}_b"]
    print(f"{m.capitalize()}: Cohen's Kappa = {cohen_kappa_score(x, y):.4f} | "
          f"Positive ratio a = {x.mean():.3f} ({int(x.sum())}), b = {y.mean():.3f} ({int(y.sum())})")

# %%
## 2. preprocess the corpus

# the data is not yet published
# a publication is currently in preparation
# this repo will be updated once the data is published

p_gXIXprose= "data/gXIXprose"
gXIXprose_files = os.listdir(p_gXIXprose)

P_metadata = "_data/metadata_updated-v2.xlsx"
gXIXprose_metadata = pd.read_excel(P_metadata)


gXIXprose_metadata = gXIXprose_metadata[["filename", "ID", "title", "gndID", "author"]]
gXIXprose_metadata['filename'] = gXIXprose_metadata['filename'].str.strip()
gXIXprose_metadata["filename"] = gXIXprose_metadata["filename"].map(
    lambda x: unicodedata.normalize("NFC", x)
)

# %%
# read all texts into a dictionary

full_texts = []

n_sentences_complete = 0
n_relevant_sentences = 0

for index, row in tqdm(gXIXprose_metadata.iterrows()):
    text_id = row["ID"]
    with open(os.path.join(p_gXIXprose, row["filename"]), "r", encoding="utf-8") as f:
        full_text = f.read()
    sentences_enumerated = dict(enumerate(sentence_tokenize(full_text)))
    sentences = {f"{text_id}_{num}": {"sentence": sentence, "length": len(sentence.split(" "))} for num, sentence in sentences_enumerated.items()}
    n_sentences_complete += len(sentences)
    for k, v in sentences.items():
        if v["length"] >= LENGTH_MINIMUM:
            full_texts.append({"text_id": text_id, "sentence_id": k, "sentence": v["sentence"], "length": v["length"]})
            n_relevant_sentences += 1

# %%
print(n_sentences_complete, n_relevant_sentences)
print((100/n_sentences_complete)*n_relevant_sentences) # percentage of considered sentences

# %%
filtered_sentences = pd.DataFrame(full_texts)
filtered_sentences.to_csv("../data/gXIXprose_sentences_complete.csv", index=False) # this should not be pushed to GIT!!

# %%
# select 500 random sentences >= 5 words 
# (make sure not more than 2 are by the same author)
df = filtered_sentences.merge(gXIXprose_metadata, left_on="text_id", right_on="ID", how="left")

# Select 500 random sentences ensuring no more than 2 sentences per author
selected_sentences = (
    df.groupby("gndID")
    .apply(lambda x: x.sample(min(len(x), 2)))
    .reset_index(drop=True)
    .sample(n=500, random_state=42)
)

# %%
## 3. Manual annotation of the 500 selected sentences


selected_sentences = selected_sentences[["sentence_id", "sentence"]]

for modality in MODALITIES:
    selected_sentences[modality] = ""


selected_sentences.to_excel("../data/classification_test_set.xlsx", index=False) # this should not be pushed to GIT!!

# %%
## Compute the Cohen's kappa for the manual annotation

annotations_a = pd.read_excel("../_data/classification_test_set_a.xlsx")
annotations_b = pd.read_excel("../_data/classification_test_set_b.xlsx")

annotations_b[MODALITIES] = annotations_b[MODALITIES].fillna(0)

annotations_a = annotations_a.rename(columns={modality: f"{modality}_a" for modality in MODALITIES})
annotations_b = annotations_b.rename(columns={modality: f"{modality}_b" for modality in MODALITIES})

annotations_merged = annotations_a.merge(annotations_b, on="sentence_id", how="inner")

results = []
for m in MODALITIES:
    pair = annotations_merged[[f"{m}_a", f"{m}_b"]].dropna().astype(int)
    a, b = pair[f"{m}_a"], pair[f"{m}_b"]

    results.append({
        "modality": m,
        "kappa": cohen_kappa_score(a, b, labels=[0, 1]),
        "positive_ratio (a / b)": f"{a.mean():.3f} / {b.mean():.3f}",
    })

kappa_df = pd.DataFrame(results).set_index("modality")
print(kappa_df.round(3))

annotations_merged.to_excel("../_data/classification_test_set_merged.xlsx", index=False) 

# %%
## 4. Manual curation of the annotations by two annotators (based on annotation guidelines)
# final annotations saved as "classification_test_set.xlsx" with a column {modality}_final for each modality

classification_test_set_final = pd.read_excel("../_data/classification_test_set.xlsx")
classification_test_set_final = classification_test_set_final.rename(columns={f"{modality}_final": modality for modality in MODALITIES})
classification_test_set_final.to_csv("../_data/classification_test_set.csv", index=False) 

# %%
## 5. LLM annotations on development set

guideline_dev = pd.read_excel("../_data/guideline_development_set.xlsx")

guideline_dev_llm = pd.DataFrame()

for modality in MODALITIES:
    if modality != "olfactory":
        test_sentences_modality = pd.read_csv(f"../_data/LLM_annotations/annotations_guideline_dev_annotations_{modality}.csv")
        test_sentences_modality = test_sentences_modality[["id", modality]]
        guideline_dev_llm = guideline_dev_llm.merge(test_sentences_modality, on="id", how="outer") if not guideline_dev_llm.empty else test_sentences_modality

guideline_dev_llm = guideline_dev_llm.rename(columns={"id": "sentence_id"})

eval_modalities = [m for m in MODALITIES if m != "olfactory"]

gold = guideline_dev.copy()
merged = guideline_dev_llm.merge(
    gold[["sentence_id"] + eval_modalities],
    on="sentence_id",
    how="inner",
    suffixes=("_llm", "_gold"),
)

for modality in eval_modalities:
    df = merged[[f"{modality}_llm", f"{modality}_gold"]].dropna()
    ground_truth = df[f"{modality}_gold"].astype(int)
    predictions = df[f"{modality}_llm"].astype(int)

    f1 = f1_score(ground_truth, predictions)
    kappa = cohen_kappa_score(ground_truth, predictions)

    print(f"{modality}: F1 = {f1:.3f}, Cohen's kappa = {kappa:.3f}, n = {len(df)}")


# %%
## 6. LLM annotations on classification test set

test_sentences_llm = pd.DataFrame()

for modality in MODALITIES:
    if modality != "olfactory":
        test_sentences_modality = pd.read_csv(f"../_data/LLM_annotations/annotations_final_test_{modality}.csv")
        test_sentences_modality = test_sentences_modality[["sentence_id", modality]]
        test_sentences_llm = test_sentences_llm.merge(test_sentences_modality, on="sentence_id", how="outer") if not test_sentences_llm.empty else test_sentences_modality


test_sentences_for_agreement = test_sentences_llm.merge(
    classification_test_set_final[["sentence_id", "visual", "haptic", "auditory"]],
    on="sentence_id",
    how="inner",
)

for modality in MODALITIES:
    if modality == "olfactory":
        continue

    df = test_sentences_for_agreement[[f"{modality}_x", f"{modality}_y"]].dropna()
    ground_truth = df[f"{modality}_y"].astype(int)
    predictions = df[f"{modality}_x"].astype(int)

    f1 = f1_score(ground_truth, predictions)
    kappa = cohen_kappa_score(ground_truth, predictions)

    print(f"{modality}: F1 = {f1:.3f}, Cohen's kappa = {kappa:.3f}")



# %%
## 7. Select 5000 Sentences for LLM annotations ("synthetic annotation set")

n_target = 5000
max_per_author = 2

# 1) Exclude the 500 already selected sentences (via text_id + sentence_id)
already_selected = selected_sentences["sentence_id"].drop_duplicates()

remaining = df.merge(already_selected, on="sentence_id", how="left", indicator=True)
remaining = remaining[remaining["_merge"] == "left_only"].drop(columns="_merge")

print(f"Remaining sentences: {len(remaining)} (before: {len(df)}, excluded: {len(df) - len(remaining)})")

# 2) Raise the per-author threshold until enough sentences are available
counts = remaining.groupby("gndID").size()
k = max_per_author
while counts.clip(upper=k).sum() < n_target and k < counts.max():
    k += 1

print(f"Threshold used per gndID: {k}")

# 3) Shuffle, take the first k per gndID, then sample n_target
pool = (
    remaining.sample(frac=1, random_state=42)
    .groupby("gndID")
    .head(k)
)

selected_sentences_5000 = (
    pool.sample(n=min(n_target, len(pool)), random_state=42)
    .reset_index(drop=True)
)

# 4) Sanity check: no overlap with the 500 already selected
overlap = selected_sentences_5000.merge(already_selected, on="sentence_id").shape[0]
assert overlap == 0, f"{overlap} sentences overlap with the 500!"

print(f"Selected: {len(selected_sentences_5000)} sentences from {selected_sentences_5000['gndID'].nunique()} gndIDs")
selected_sentences_5000

synthetic_annotation_set = selected_sentences_5000[["sentence_id", "sentence"]].copy()
synthetic_annotation_set.to_csv("../_data/synthetic_annotation_set.csv", index=False) # this should not be pushed to GIT!!

## these sentences are annotated by the LLM using the corresponding script and the results are saved in "synthetic_annotation_set_annotated.csv"


# %%
### 8. the olfactory modality

synthetic_annotation_set = pd.read_csv("../_data/synthetic_annotation_set_annotated.csv")
synthetic_annotation_set_olfactory = oc.annotate_missing(synthetic_annotation_set)

classification_test_set_final = classification_test_set_final.rename(columns={f"olfactory": "olfactory_gt"})
classification_test_set_final_olfactory = oc.annotate_missing(classification_test_set_final)
ground_truth = classification_test_set_final_olfactory["olfactory_gt"]
predictions = classification_test_set_final_olfactory["olfactory"]

precision = precision_score(ground_truth, predictions, zero_division=0)
recall = recall_score(ground_truth, predictions, zero_division=0)
f1 = f1_score(ground_truth, predictions, zero_division=0)

print(f"Precision: {precision:.3f}, Recall: {recall:.3f}, F1: {f1:.3f}")



# %%
## 9. Annotate the complete corpus

filtered_sentences = pd.read_csv("../_data/gXIXprose_sentences_complete.csv")
classification_test_set = pd.read_excel("../_data/classification_test_set.xlsx")
synthetic_annotation_set = pd.read_csv("../_data/synthetic_annotation_set_annotated.csv")

sentences_to_annotate = filtered_sentences[
    ~filtered_sentences["sentence_id"].isin(classification_test_set["sentence_id"]) &
    ~filtered_sentences["sentence_id"].isin(synthetic_annotation_set["sentence_id"])
]

print(len(filtered_sentences)-len(sentences_to_annotate))

sentences_to_annotate.to_csv("../_data/sentences_to_annotate.csv", index=False)

# sentences are annotated in the corresponding script and the results are saved in "gXIXprose_complete_annotated.csv"

# %%
## 10. combine all sentences into one dataset

human_annotations = pd.read_excel("../_data/classification_test_set.xlsx")
LLM_annotations = pd.read_csv("../_data/synthetic_annotation_set_annotated.csv")
classifier_annotations = pd.read_csv("../_data/gXIXprose_complete_annotated.csv")

gXIXprose_annotated = pd.concat([human_annotations, LLM_annotations, classifier_annotations], ignore_index=True)

# in addition, annotate the sentences for the olfactory modality
gXIXprose_annotated = oc.annotate_missing(gXIXprose_annotated)


# %%
# 11. plot all annotations on the full corpus

def upset_manual(mask, max_combos=None, figsize=(8, 5), title=None,
                 set_axis_end=7_560_000, top_axis_max=760_000,
                 min_bar_frac=0.01):
    """mask: DataFrame with bool columns (one column per modality)."""
    mask = mask.fillna(False).astype(bool)

    totals = mask.sum().sort_values(ascending=True)
    mask = mask[totals.index]
    cols = list(mask.columns)

    counts = mask.groupby(cols).size().sort_values(ascending=False)
    if max_combos:
        counts = counts.head(max_combos)
    combos = [tuple(bool(v) for v in idx) for idx in counts.index]
    values = counts.values

    n_combos, n_sets = len(combos), len(cols)
    x = np.arange(n_combos)
    y = np.arange(n_sets)

    plain_int = FuncFormatter(lambda v, _: f"{int(v)}")
    dot_off, dot_on, shade = "#cccccc", "black", "#f0f0f0"

    fig = plt.figure(figsize=figsize)
    gs = GridSpec(2, 3, width_ratios=[1.3, 1.2, 5], height_ratios=[3, 2],
                  hspace=0.05, wspace=0, figure=fig,
                  left=0.02, right=0.98, top=0.92, bottom=0.08)
    ax_bar = fig.add_subplot(gs[0, 2])
    ax_mat = fig.add_subplot(gs[1, 2], sharex=ax_bar)
    ax_lab = fig.add_subplot(gs[1, 1], sharey=ax_mat)
    ax_tot = fig.add_subplot(gs[1, 0], sharey=ax_mat)

    # --- Top: intersection sizes (counts rotated by 90°) ---
    ax_bar.bar(x, values, width=0.5, color="black", zorder=3)
    for xi, v in zip(x, values):
        ax_bar.text(xi, min(v, top_axis_max), f" {v}", ha="center", va="bottom",
                    rotation=90, fontsize=10)
    ax_bar.set_ylim(0, top_axis_max)
    ax_bar.set_ylabel("Intersection size")
    ax_bar.yaxis.set_major_formatter(plain_int)
    ax_bar.grid(axis="y", color="#bbbbbb", lw=0.8, zorder=0)
    ax_bar.set_axisbelow(True)
    ax_bar.tick_params(axis="x", bottom=False, labelbottom=False)
    for s in ("top", "right", "left"):
        ax_bar.spines[s].set_visible(False)
    if title:
        ax_bar.set_title(title)

    # --- Alternating row shading ---
    for ax in (ax_tot, ax_lab, ax_mat):
        for yi in y[::2]:
            ax.axhspan(yi - 0.5, yi + 0.5, color=shade, zorder=0, lw=0)

    # --- Matrix ---
    for xi, combo in zip(x, combos):
        active = [yi for yi, on in zip(y, combo) if on]
        ax_mat.scatter([xi] * n_sets, y, s=170, color=dot_off, zorder=2)
        if active:
            ax_mat.scatter([xi] * len(active), active, s=170, color=dot_on, zorder=3)
            if len(active) > 1:
                ax_mat.plot([xi, xi], [min(active), max(active)],
                            color=dot_on, lw=2.5, zorder=2)
    ax_mat.set_xlim(-0.6, n_combos - 0.4)
    ax_mat.set_ylim(-0.5, n_sets - 0.5)
    ax_mat.set_xticks([])
    ax_mat.tick_params(left=False, labelleft=False)
    for s in ax_mat.spines.values():
        s.set_visible(False)

    # --- Modality names ---
    for yi, name in zip(y, cols):
        ax_lab.text(0.95, yi, name, transform=ax_lab.get_yaxis_transform(),
                    ha="right", va="center", fontsize=10)
    ax_lab.axis("off")

    # --- Left: set sizes, axis 0 ... set_axis_end (rounded up) ---
    # Minimum visible bar length for small but non-zero counts
    min_len = min_bar_frac * set_axis_end
    bar_len = np.where(totals.values > 0,
                       np.maximum(totals.values, min_len),
                       0)

    ax_tot.barh(y, bar_len, height=0.5, color="black", zorder=3)
    for yi, v, L in zip(y, totals.values, bar_len):
        ax_tot.text(L, yi, f"{v} ", va="center", ha="right", fontsize=10)  # true value

    ax_tot.set_xlim(set_axis_end * 1.6, 0)           # inverted, room for the count text
    ax_tot.xaxis.set_major_formatter(plain_int)
    ax_tot.set_xticks([0, set_axis_end])
    ax_tot.tick_params(left=False, labelleft=False)
    for s in ("top", "left", "right"):
        ax_tot.spines[s].set_visible(False)

    return fig

# Usage
mask = gXIXprose_annotated[MODALITIES].fillna(False).astype(bool)

os.makedirs("../output", exist_ok=True)   # creates the folder if it doesn't exist

fig = upset_manual(mask, set_axis_end=8_000_000, top_axis_max=760_000, min_bar_frac=0.01)
fig.savefig("../output/upset-plot.png", dpi=300, bbox_inches="tight")
