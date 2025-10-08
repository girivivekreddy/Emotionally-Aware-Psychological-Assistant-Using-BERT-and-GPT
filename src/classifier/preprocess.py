# src/classifier/preprocess.py
import pandas as pd
import json
import re

# Load coarse label mapping
LABEL_MAP = json.load(open("data/label_map.json"))

# --- Helper functions ---
def clean_text(s):
    """Remove URLs, emails, phone numbers, extra spaces."""
    s = str(s).strip()
    s = re.sub(r"http\S+", "", s)
    s = re.sub(r"\S+@\S+", "[email]", s)
    s = re.sub(r"\b\d{7,}\b", "[phone]", s)
    s = re.sub(r"\s+", " ", s)
    return s

def map_label(fine_label):
    """Map fine-grained label to coarse label."""
    return LABEL_MAP.get(str(fine_label), "other")

def parse_label_list(s):
    """Extract integers from string like '[ 8 20]' or '[8,20]'."""
    nums = re.findall(r'\d+', str(s))
    return [int(n) for n in nums]

# --- Preprocessing functions ---
def preprocess_goemotions():
    for split in ["train","validation","test"]:
        df = pd.read_csv(
            f"data/raw/go_emotions_{split}.csv",
            quotechar='"',
            on_bad_lines='skip',
            encoding='utf-8'
        )
        df["text"] = df["text"].apply(clean_text)
        # Pick first label (if exists) and map to coarse label
        df["label"] = df["labels"].apply(
            lambda x: map_label(str(parse_label_list(x)[0])) if parse_label_list(x) else "neutral"
        )
        df.to_csv(f"data/processed/goemotions_{split}.csv", index=False)
        print(f"Saved data/processed/goemotions_{split}.csv")

def preprocess_empathetic():
    for split, filename in [("train","train.csv"),("valid","valid.csv"),("test","test.csv")]:
        df = pd.read_csv(
            f"data/raw/empatheticdialogues/{filename}",
            quotechar='"',
            on_bad_lines='skip',
            encoding='utf-8'
        )
        df["text"] = df["utterance"].apply(clean_text)           # correct text column
        df["label"] = df["tags"].fillna("other").apply(map_label) # correct label column with fallback
        df.to_csv(f"data/processed/empathetic_{split}.csv", index=False)
        print(f"Saved data/processed/empathetic_{split}.csv")

# --- Main execution ---
if __name__ == "__main__":
    preprocess_goemotions()
    preprocess_empathetic()

