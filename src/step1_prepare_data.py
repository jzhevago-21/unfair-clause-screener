"""Step 1. Download the clauses, remove leaks and repeats, and report the counts."""
import json

import pandas as pd
from datasets import load_dataset
from huggingface_hub import snapshot_download

from common import DATA, DATASET, LABEL_SEPARATOR, MINILM, MODELS, RESULTS, match_key
from versions import DATASET_REVISION, MINILM_REVISION

SPLITS = ["train", "validation", "test"]


def main():
    for folder in (DATA, MODELS, RESULTS):
        folder.mkdir(exist_ok=True)

    raw = load_dataset(DATASET, "unfair_tos", revision=DATASET_REVISION)
    names = raw["train"].features["labels"].feature.names
    (RESULTS / "label_names.json").write_text(json.dumps(names, indent=2) + "\n")

    frames = {}
    for split in SPLITS:
        df = pd.DataFrame({"text": raw[split]["text"], "labels": raw[split]["labels"]})
        df["row"] = range(len(df))
        df["key"] = df["text"].map(match_key)
        df["labels"] = df["labels"].map(lambda ids: LABEL_SEPARATOR.join(names[i] for i in ids))
        df["flagged"] = df["labels"] != ""
        frames[split] = df

    test_keys = set(frames["test"]["key"])
    counts, clean = [], {}
    for split in SPLITS:
        df = frames[split]
        in_test = df["key"].isin(test_keys) if split != "test" else pd.Series(False, df.index)
        kept = df[~in_test]
        disagree = (kept.groupby("key")["labels"].nunique() > 1).sum()
        deduped = kept.drop_duplicates("key", keep="first").reset_index(drop=True)
        counts.append({
            "split": split,
            "original": len(df),
            "removed_also_in_test": int(in_test.sum()),
            "removed_repeats": len(kept) - len(deduped),
            "final": len(deduped),
            "flagged_final": int(deduped["flagged"].sum()),
            "flagged_share": round(deduped["flagged"].mean(), 4),
            "repeated_clauses_with_different_labels": int(disagree),
            "no_letters_or_digits": int((deduped["key"] == "").sum()),
        })
        clean[split] = deduped
        deduped.drop(columns="key").to_parquet(DATA / f"{split}.parquet")
    pd.DataFrame(counts).to_csv(RESULTS / "data_counts.csv", index=False)

    assert not set(clean["train"]["key"]) & test_keys
    assert not set(clean["validation"]["key"]) & test_keys

    ledgar = load_dataset(DATASET, "ledgar", split="train", revision=DATASET_REVISION)
    ledgar_text = pd.DataFrame({"text": ledgar["text"]})
    ledgar_text.to_parquet(DATA / "ledgar_train.parquet")

    extra = {
        "validation_clauses_also_in_train":
            int(clean["validation"]["key"].isin(set(clean["train"]["key"])).sum()),
        "ledgar_train_clauses": len(ledgar_text),
        "ledgar_clauses_also_in_test": int(ledgar_text["text"].map(match_key).isin(test_keys).sum()),
        "dataset_revision": DATASET_REVISION,
        "minilm_revision": MINILM_REVISION,
    }
    (RESULTS / "data_notes.json").write_text(json.dumps(extra, indent=2) + "\n")

    snapshot_download(MINILM, revision=MINILM_REVISION, local_dir=MODELS / "minilm",
                      allow_patterns=["*.json", "*.txt", "model.safetensors", "1_Pooling/*"])

    print(pd.DataFrame(counts).T.to_string(header=False))
    print(json.dumps(extra, indent=2))


if __name__ == "__main__":
    main()
