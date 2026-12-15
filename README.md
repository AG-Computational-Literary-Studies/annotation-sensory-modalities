# Sensory Modalities in 19th-Century German Prose

Analysis pipeline for detecting and quantifying **sensory language** (visual, haptic, auditory, olfactory) in a corpus of 19th-century German prose (`gXIXprose`).

The pipeline segments the corpus into sentences, builds a human-annotated gold standard, evaluates LLM-based annotation against it, extends the annotation to the whole corpus with a Bert-based classifier, and visualizes how the modalities co-occur.

> **Status:** The corpus and annotation data are not yet published. A publication is in preparation, and this repository will be updated once the data is released. Until then, the script documents the method but cannot be run end-to-end without the data.

---

## Modalities

| Modality    | Column name  | Annotated by                                  |
|-------------|--------------|-----------------------------------------------|
| Visual      | `visual`     | Humans (gold standard), LLM, corpus-wide LLM  |
| Haptic      | `haptic`     | Humans (gold standard), LLM, corpus-wide LLM  |
| Auditory    | `auditory`   | Humans (gold standard), LLM, corpus-wide LLM  |
| Olfactory   | `olfactory`  | Humans (gold standard), `olfactory_classifier` |

Each sentence receives a binary label (0/1) per modality, so a sentence can carry several modalities at once.

---



### Annotation sources by sentence group

| Group | Size | Source of labels |
|-------|------|------------------|
| Development set | 272 | Human annotators used to develop annotation guidelines and test LLMs (curated) |
| Classification test set | 500 | Human annotators (curated) |
| Synthetic annotation set | 5,000 | LLM |
| Remainder of the corpus | all other sentences | BERT Classifier (separate annotation script) |

Olfactory labels for all groups are added by `olfactory_classifier` (`oc.annotate_missing`).

---




## Citation

*Forthcoming. A citation will be added once the publication is available.*


