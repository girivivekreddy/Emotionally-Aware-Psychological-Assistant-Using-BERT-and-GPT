import torch
import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, classification_report
from tqdm import tqdm

# =====================================================
# CONFIG
# =====================================================
MODEL_DIR = "models/roberta-emotion/final_balanced_dataset"
TEST_FILE = "data/processed/goemotions_test_clean.csv"
MAX_LEN = 128
BATCH_SIZE = 16

# =====================================================
# LOAD MODEL + TOKENIZER
# =====================================================
print(f"Loading model from {MODEL_DIR}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# =====================================================
# LOAD TEST DATA
# =====================================================
test_df = pd.read_csv(TEST_FILE)

if test_df["label"].dtype == object:
    le = LabelEncoder()
    test_df["label"] = le.fit_transform(test_df["label"])

texts = test_df["text"].astype(str).tolist()
labels = test_df["label"].astype(int).tolist()

# =====================================================
# BATCHED INFERENCE
# =====================================================
all_preds = []

for i in tqdm(range(0, len(texts), BATCH_SIZE), desc="Evaluating"):
    batch_texts = texts[i:i + BATCH_SIZE]
    encodings = tokenizer(
        batch_texts,
        truncation=True,
        padding=True,
        max_length=MAX_LEN,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        outputs = model(**encodings)
        preds = torch.argmax(outputs.logits, dim=-1)
        all_preds.extend(preds.cpu().numpy())

all_preds = np.array(all_preds)

# =====================================================
# METRICS
# =====================================================
acc = accuracy_score(labels, all_preds)
f1 = f1_score(labels, all_preds, average="weighted")

print(f"\n✅ Model Evaluation Results ({MODEL_DIR})")
print(f"Accuracy: {acc * 100:.2f}%")
print(f"Weighted F1: {f1 * 100:.2f}%\n")

print("Detailed Classification Report:\n")
print(classification_report(labels, all_preds))

