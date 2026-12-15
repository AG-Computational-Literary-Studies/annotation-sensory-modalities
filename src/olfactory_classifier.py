#!/usr/bin/env python3
"""
Olfactory sentence classifier (rule-based, regex).

MODE = "annotation"
    Reads a table with a "sentence" column and adds a binary "olfactory" column
    (1 = olfactory match, 0 = no match). The result is saved to a CSV file.

MODE = "testing"
    Reads a table with a "sentence" column AND a gold-standard "olfactory"
    column (0/1). Predictions are computed and precision, recall and F1 are
    reported. Predictions are stored in "olfactory_pred" so the gold column
    is never overwritten.

Usage (interactive – you will be prompted for anything you leave out):
    python olfactory_classifier.py

Usage (non-interactive):
    python olfactory_classifier.py --mode annotation --input data.csv --output out.csv
    python olfactory_classifier.py --mode testing    --input gt.xlsx
"""

import argparse
import re
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

MODE = None  # "annotation" or "testing" (None -> taken from CLI / prompt)

SENTENCE_COL = "sentence"
LABEL_COL = "olfactory"
PRED_COL = "olfactory_pred"

LATEX_OUTPUT_DIR = Path("../output2")  # relative to the working directory

# "*" is a wildcard. Because the pattern is used with re.search(), leading and
# trailing wildcards are implicit, so e.g. "*duft*" and "duft" behave the same.
WORDS = [
    "*duft*",
    "*geruch*",
    "*gestank*",
    "(?<!in)stink*",
    "stank*",
    "(?<!g)(?<!k)(?<!ma)riech*",
    "(?<!k)(?<!sp)(?<!b)roch*",  # exclude e.g. "kroch", "gesprochen", "abgebrochen"
    "*parfum*",
    "*parfüm*",
    "aroma*",
    "olfaktor*",
    "mief*",
    "moderg*",
    "modernd*",
    "modrig*",
    "dünsten",
    "ausdünst*"
]


def build_pattern(words=WORDS) -> re.Pattern:
    """Turn the wildcard word list into one compiled regex."""
    parts = []
    for word in words:
        # inner wildcards -> '.*'; outer ones are redundant for re.search
        parts.append(word.strip("*").replace("*", ".*"))
    return re.compile("|".join(parts), re.IGNORECASE)


PATTERN = build_pattern()


# --------------------------------------------------------------------------- #
# I/O helpers
# --------------------------------------------------------------------------- #

def read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix == ".tsv":
        return pd.read_csv(path, sep="\t")
    return pd.read_csv(path)


def ask(prompt: str, default: str | None = None) -> str:
    suffix = f" [{default}]" if default else ""
    while True:
        answer = input(f"{prompt}{suffix}: ").strip().strip("'\"")
        if answer:
            return answer
        if default is not None:
            return default


def ask_mode() -> str:
    while True:
        answer = ask("Mode (annotation / testing)", "annotation").lower()
        if answer in {"annotation", "testing"}:
            return answer
        print("Please enter 'annotation' or 'testing'.")


# --------------------------------------------------------------------------- #
# Core functions
# --------------------------------------------------------------------------- #

def predict(sentences: pd.Series, pattern: re.Pattern = PATTERN) -> list[int]:
    """Return 1 for every sentence that matches the pattern, else 0."""
    return [
        int(bool(pattern.search(s))) if isinstance(s, str) else 0
        for s in tqdm(sentences, desc="Annotating sentences")
    ]


def annotate_sentences(df: pd.DataFrame, pattern: re.Pattern = PATTERN) -> pd.DataFrame:
    df = df.copy()
    df[LABEL_COL] = predict(df[SENTENCE_COL], pattern)
    return df


def evaluate_classifier(df: pd.DataFrame, pattern: re.Pattern = PATTERN,
                        verbose: bool = True):
    """Compare pattern predictions with the gold 'olfactory' column."""
    gold = pd.to_numeric(df[LABEL_COL], errors="coerce")
    if gold.isna().any():
        raise ValueError(f"Column '{LABEL_COL}' contains non-numeric/missing values.")
    gold = gold.astype(int)
    pred = pd.Series(predict(df[SENTENCE_COL], pattern), index=df.index)

    tp = int(((pred == 1) & (gold == 1)).sum())
    fp = int(((pred == 1) & (gold == 0)).sum())
    fn = int(((pred == 0) & (gold == 1)).sum())
    tn = int(((pred == 0) & (gold == 0)).sum())

    if verbose:
        for idx in df.index[(pred == 1) & (gold == 0)]:
            print(f"False positive: '{df.at[idx, SENTENCE_COL]}'")
        for idx in df.index[(pred == 0) & (gold == 1)]:
            print(f"False negative: '{df.at[idx, SENTENCE_COL]}'")

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return {"precision": precision, "recall": recall, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}, pred


def _latex_escape(text: str) -> str:
    for char, repl in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"),
                       ("$", r"\$"), ("#", r"\#"), ("_", r"\_"),
                       ("{", r"\{"), ("}", r"\}")]:
        text = text.replace(char, repl)
    return text


def write_latex_table(metrics: dict, name: str,
                      output_dir: Path = LATEX_OUTPUT_DIR) -> Path:
    """Write evaluation results as a LaTeX table to output_dir (created if missing).

    Requires the `booktabs` package in your LaTeX document.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{name}_metrics.tex"

    label = f"tab:{name}_metrics".replace("_", "-")
    caption = _latex_escape(f"Evaluation of the olfactory classifier on {name}")
    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Dataset & Precision & Recall & F1 & TP & FP & FN & TN \\",
        r"\midrule",
        f"{_latex_escape(name)} & {metrics['precision']:.3f} & {metrics['recall']:.3f} "
        f"& {metrics['f1']:.3f} & {metrics['tp']} & {metrics['fp']} "
        f"& {metrics['fn']} & {metrics['tn']} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\end{table}",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def annotate_missing(df: pd.DataFrame, pattern: re.Pattern = PATTERN,
                     inplace: bool = False) -> pd.DataFrame:
    """Annotate only the rows whose 'olfactory' value is NaN.

    Existing labels stay untouched. If the 'olfactory' column does not exist
    yet, it is created and all rows are annotated. Rows with a missing
    sentence get 0.
    """
    if SENTENCE_COL not in df.columns:
        raise ValueError(f"DataFrame needs a '{SENTENCE_COL}' column.")
    if not inplace:
        df = df.copy()
    if LABEL_COL not in df.columns:
        df[LABEL_COL] = float("nan")

    mask = df[LABEL_COL].isna()
    if mask.any():
        df.loc[mask, LABEL_COL] = predict(df.loc[mask, SENTENCE_COL], pattern)
        df[LABEL_COL] = df[LABEL_COL].astype(int)
    return df


def annotate_file(input_path, output_path=None, save=True) -> pd.DataFrame:
    """Annotate a CSV/TSV/XLSX file with a 'sentence' column.

    Returns the annotated DataFrame; saves a CSV unless save=False.
    Default output: <input>_olfactory.csv next to the input.
    """
    input_path = Path(input_path).expanduser()
    df = read_table(input_path)
    if SENTENCE_COL not in df.columns:
        raise ValueError(f"Input needs a '{SENTENCE_COL}' column. Found: {list(df.columns)}")
    out = annotate_sentences(df)
    if save:
        output_path = Path(output_path) if output_path else \
            input_path.with_name(f"{input_path.stem}_olfactory.csv")
        out.to_csv(output_path, index=False)
    return out


def test_file(input_path, latex=True, verbose=True) -> dict:
    """Evaluate the classifier on a file with 'sentence' and gold 'olfactory' columns.

    Returns the metrics dict (precision, recall, f1, tp, fp, fn, tn) and
    optionally writes a LaTeX table to ../output2.
    """
    input_path = Path(input_path).expanduser()
    df = read_table(input_path)
    for col in (SENTENCE_COL, LABEL_COL):
        if col not in df.columns:
            raise ValueError(f"Testing needs a '{col}' column. Found: {list(df.columns)}")
    metrics, _ = evaluate_classifier(df, verbose=verbose)
    if latex:
        write_latex_table(metrics, input_path.stem)
    return metrics


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser(description="Rule-based olfactory sentence classifier.")
    parser.add_argument("--mode", choices=["annotation", "testing"], default=MODE)
    parser.add_argument("--input", help="Path to input CSV/TSV/XLSX")
    parser.add_argument("--output", help="Output CSV path (default: <input>_olfactory.csv)")
    args = parser.parse_args()

    mode = args.mode or ask_mode()
    input_path = Path(args.input or ask("Path to input file")).expanduser()
    if not input_path.is_file():
        sys.exit(f"Input file not found: {input_path}")

    df = read_table(input_path)

    if SENTENCE_COL not in df.columns:
        sys.exit(f"Input needs a '{SENTENCE_COL}' column. Found: {list(df.columns)}")

    if mode == "testing":
        if LABEL_COL not in df.columns:
            sys.exit(f"Testing mode needs a gold-standard '{LABEL_COL}' column. "
                     f"Found: {list(df.columns)}")
        metrics, pred = evaluate_classifier(df)
        print(f"\nTP={metrics['tp']}  FP={metrics['fp']}  "
              f"FN={metrics['fn']}  TN={metrics['tn']}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall:    {metrics['recall']:.4f}")
        print(f"F1:        {metrics['f1']:.4f}")

        tex_path = write_latex_table(metrics, input_path.stem)
        print(f"LaTeX table saved to {tex_path}")

        if args.output:  # optional: save predictions next to the gold labels
            out = df.copy()
            out[PRED_COL] = pred
            out.to_csv(args.output, index=False)
            print(f"Predictions saved to {args.output}")

    else:  # annotation
        if LABEL_COL in df.columns:
            print(f"Note: existing '{LABEL_COL}' column will be overwritten.")
        out = annotate_sentences(df)
        output_path = Path(args.output) if args.output else \
            input_path.with_name(f"{input_path.stem}_olfactory.csv")
        out.to_csv(output_path, index=False)
        print(f"Annotated {len(out)} sentences "
              f"({int(out[LABEL_COL].sum())} olfactory). Saved to {output_path}")


if __name__ == "__main__":
    main()
