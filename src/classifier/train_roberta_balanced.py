# src/classifier/train_roberta_weighted.py
import os, json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.nn import CrossEntropyLoss
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, classification_report
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)

# =========================
# CONFIG
# =========================
MODEL_NAME = "roberta-base"
OUT_DIR = "models/roberta-emotion"
MAX_LEN = 128
BATCH_SIZE = 16
EPOCHS = 6              # try 6–8; early stopping will stop if it plateaus
SEED = 42

os.makedirs(OUT_DIR, exist_ok=True)
torch.manual_seed(SEED)
np.random.seed(SEED)

# =========================
# LOAD 6-CLASS CLEAN DATA
# =========================
train_df = pd.read_csv("data/processed/goemotions_balanced_unique_15000.csv")
val_df   = pd.read_csv("data/processed/goemotions_validation_clean.csv")
test_df  = pd.read_csv("data/processed/goemotions_test_clean.csv")

train_df = train_df[["text", "label"]].copy()
val_df   = val_df[["text", "label"]].copy()
test_df  = test_df[["text", "label"]].copy()

# =========================
# LABEL ENCODING (strings -> ints)
# =========================
le = LabelEncoder()
train_df["label"] = le.fit_transform(train_df["label"].astype(str))
val_df["label"]   = le.transform(val_df["label"].astype(str))
test_df["label"]  = le.transform(test_df["label"].astype(str))

id2name = {i: cls for i, cls in enumerate(le.classes_)}
name2id = {v: k for k, v in id2name.items()}

print("TRAIN label counts:\n", train_df["label"].value_counts())
print("VAL   label counts:\n", val_df["label"].value_counts())
print("TEST  label counts:\n", test_df["label"].value_counts())

# Save mapping (for your app)
with open("data/processed/label_mapping_6cls.json", "w") as f:
    json.dump(
        {
            "id2label": {int(i): str(n) for i, n in id2name.items()},
            "label2id": {str(n): int(i) for n, i in name2id.items()},
        },
        f,
        indent=2,
    )

# =========================
# DATASET
# =========================
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

class EmotionDataset(Dataset):
    def __init__(self, df, tok, max_len=128):
        self.texts = df["text"].astype(str).tolist()
        self.labels = df["label"].astype(int).tolist()
        self.tok = tok
        self.max_len = max_len

    def __len__(self): return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tok(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item

train_dataset = EmotionDataset(train_df, tokenizer, MAX_LEN)
val_dataset   = EmotionDataset(val_df, tokenizer, MAX_LEN)
test_dataset  = EmotionDataset(test_df, tokenizer, MAX_LEN)

# =========================
# GLOBAL CLASS WEIGHTS (stable)
# =========================
num_labels = len(le.classes_)
train_labels_tensor = torch.tensor(train_df["label"].values, dtype=torch.long)
class_counts = torch.bincount(train_labels_tensor, minlength=num_labels).float().clamp_min(1)
class_weights = (1.0 / class_counts)
class_weights = (class_weights / class_weights.sum() * class_weights.numel())

# =========================
# MODEL
# =========================
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=num_labels,
    id2label={i: id2name[i] for i in range(num_labels)},
    label2id={id2name[i]: i for i in range(num_labels)},
)

# =========================
# TRAINER with:
#  - global class-weighted loss
#  - WeightedRandomSampler (balanced batches, keep ALL data)
# =========================
class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels").long()
        outputs = model(**inputs)
        logits = outputs.logits.float()

        w = class_weights.to(logits.device)
        loss_fct = CrossEntropyLoss(weight=w)
        loss = loss_fct(logits.view(-1, model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss

    def get_train_dataloader(self):
        # Balanced sampling without discarding data
        labels = torch.tensor(self.train_dataset.labels, dtype=torch.long)
        per_sample_w = (1.0 / class_counts[labels]).double()  # inverse-frequency per sample
        sampler = WeightedRandomSampler(
            weights=per_sample_w,
            num_samples=len(self.train_dataset),   # one "epoch" ~ one pass worth of samples
            replacement=True,
        )
        return DataLoader(
            self.train_dataset,
            batch_size=self.args.train_batch_size,
            sampler=sampler,
            collate_fn=self.data_collator,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
        )

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "f1_weighted": float(f1_score(labels, preds, average="weighted")),
    }

# =========================
# ARGS  (NOTE: eval_strategy 👇)
# =========================
training_args = TrainingArguments(
    output_dir=OUT_DIR,
    eval_strategy="epoch",          # correct for your installed version
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    num_train_epochs=EPOCHS,
    weight_decay=0.01,
    warmup_ratio=0.1,
    gradient_accumulation_steps=1,
    logging_dir="logs",
    logging_steps=50,
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="f1_weighted",
    greater_is_better=True,
    report_to=None,
)

trainer = WeightedTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
)

# =========================
# TRAIN
# =========================
trainer.train()

# =========================
# TEST
# =========================
res = trainer.predict(test_dataset)
preds = np.argmax(res.predictions, axis=-1)
labels = res.label_ids
print("\nTest metrics:", compute_metrics((res.predictions, labels)))
print("\nClassification report:\n")
print(classification_report(labels, preds, target_names=[id2name[i] for i in range(num_labels)]))

# =========================
# SAVE
# =========================
final_dir = os.path.join(OUT_DIR, "final_balanced_dataset")
trainer.save_model(final_dir)
tokenizer.save_pretrained(final_dir)
print("\n✅ Training complete. Model + tokenizer saved to:", final_dir)

