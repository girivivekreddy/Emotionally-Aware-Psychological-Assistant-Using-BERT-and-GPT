import pandas as pd
import re
from pathlib import Path

ID2GOEMOTION = {
    0: "admiration", 1: "amusement", 2: "anger", 3: "annoyance", 4: "approval",
    5: "caring", 6: "confusion", 7: "curiosity", 8: "desire", 9: "disappointment",
    10: "disapproval", 11: "disgust", 12: "embarrassment", 13: "excitement",
    14: "fear", 15: "gratitude", 16: "grief", 17: "joy", 18: "love",
    19: "nervousness", 20: "optimism", 21: "pride", 22: "realization",
    23: "relief", 24: "remorse", 25: "sadness", 26: "surprise", 27: "neutral"
}


def normalize_text(text: str) -> str:
    """Cleans a text field by removing excess quotes, spaces, and weird punctuation."""
    if not isinstance(text, str):
        return ""
    # Normalize fancy quotes and apostrophes
    text = text.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'")

    # Remove triple/double quotes and surrounding commas
    text = re.sub(r'"+', '"', text)  # collapse repeated quotes
    text = text.strip('"').strip("'").strip(" ,")
    text = re.sub(r'\s+', ' ', text)  # collapse whitespace
    return text.strip()


def clean_goemotions_file(file_in, file_out):
    cleaned_rows = []

    with open(file_in, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("text"):
                continue

            # Try to capture text before the first comma and label inside brackets
            # Handles: text,[27],id,label  OR text [27] id label
            label_match = re.search(r"\[(\d+)\]", line)
            label = label_match.group(1) if label_match else None

            # Extract text before the first bracket
            text_part = re.split(r"\[", line, 1)[0]
            text = normalize_text(text_part)

            if text and label:
                cleaned_rows.append({"text": text, "label": int(label)})

    # Create DataFrame and save clean CSV
    df = pd.DataFrame(cleaned_rows)
    df.to_csv(file_out, index=False)
    print(f"✅ Cleaned {len(df)} rows -> {file_out}")


if __name__ == "__main__":
    base = Path("data/processed")

    clean_goemotions_file(base / "goemotions_train.csv", base / "goemotions_train_clean.csv")
    clean_goemotions_file(base / "goemotions_validation.csv", base / "goemotions_validation_clean.csv")
    clean_goemotions_file(base / "goemotions_test.csv", base / "goemotions_test_clean.csv")


from emotion_mapping import GOEMOTIONS_TO_BASIC

def collapse_emotions(df):
    df["label"] = df["label"].map(ID2GOEMOTION)             # convert number → original emotion
    df["label"] = df["label"].map(GOEMOTIONS_TO_BASIC)      # convert original → 6 basic emotions
    df = df.dropna(subset=["label"])
    return df


base = Path("data/processed")

for split in ["goemotions_train_clean.csv", "goemotions_validation_clean.csv", "goemotions_test_clean.csv"]:
    fpath = base / split
    df = pd.read_csv(fpath)
    df = collapse_emotions(df)
    df.to_csv(fpath, index=False)
    print(f"✅ Collapsed to 6 emotions -> {fpath}")

