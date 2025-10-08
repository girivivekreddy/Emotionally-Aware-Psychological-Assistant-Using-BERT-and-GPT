# src/classifier/train_bert.py
import os
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.nn import CrossEntropyLoss
from sklearn.metrics import accuracy_score, f1_score, classification_report
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer

# ======================
# Config
# ======================
MODEL_NAME = "bert-base-uncased"
OUT_DIR = "models/bert-emotion"
MAX_LEN = 128
BATCH_SIZE = 16
EPOCHS = 3
EMOTIONS = ["neutral", "joy", "anger", "surprise", "sadness", "fear"]  # fixed order
os.makedirs(OUT_DIR, exist_ok=True)

# ======================
# Load collapsed & cleaned data
# ======================
train_df = pd.read_csv("data/processed/goemotions_train_clean.csv")
val_df   = pd.read_csv("data/processed/goemotions_validation_clean.csv")
test_df  = pd.read_csv("data/processed/goemotions_test_clean.csv")

# Keep only needed columns
train_df = train_df[["text", "label"]].copy()
val_df   = val_df[["text", "label"]].copy()
test_df  = test_df[["text", "label"]].copy()

# Enforce label vocabulary (strings -> ids)
label2id = {name: i for i, name in enumerate(EMOTIONS)}
id2label = {i: name for name, i in label2id.items()}

for df in (train_df, val_df, test_df):
    # drop anything outside our six labels (should not happen but safe)
    df[:] = df[df["label"].isin(EMOTIONS)]

train_df["label"] = train_df["label"].map(label2id).astype(int)
val_df["label"]   = val_df["label"].map(label2id).astype(int)
test_df["label"]  = test_df["label"].map(label2id).astype(int)

print("TRAIN label counts:\n", train_df["label"].value_counts().sort_index())
print("VAL   label counts:\n",   val_df["label"].value_counts().sort_index())
print("TEST  label counts:\n",  test_df["label"].value_counts().sort_index())

# Save mapping (for inference)
with open("data/processed/label_mapping.json", "w") as f:
    json.dump(
        {
            "id2label": {int(i): str(id2label[i]) for i in range(len(EMOTIONS))},
            "label2id": {str(k): int(v) for k, v in label2id.items()},
        },
        f,
        indent=2,
    )

# ======================
# Dataset
# ======================
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

class EmotionDataset(Dataset):
    def __init__(self, df, tokenizer, max_len=128):
        self.texts = df["text"].astype(str).tolist()
        self.labels = df["label"].astype(int).tolist()
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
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

# quick sanity
b0 = train_dataset[0]
print("\n=== One sample ===")
for k, v in b0.items():
    print(k, v.shape, v.dtype)

# ======================
# Balancing: class & sample weights
# ======================
num_labels = len(EMOTIONS)
counts = np.bincount(train_df["label"].values, minlength=num_labels).astype(np.float32)
counts[counts == 0] = 1.0
class_weights = 1.0 / counts
class_weights = class_weights / class_weights.mean()  # mean ~ 1.0

# Weighted sampling: pick more from rare classes
sample_weights = class_weights[train_df["label"].values]
sampler = WeightedRandomSampler(
    weights=torch.as_tensor(sample_weights, dtype=torch.double),
    num_samples=len(sample_weights),
    replacement=True,
)

# ======================
# Model
# ======================
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=num_labels,
    id2label={i: id2label[i] for i in range(num_labels)},
    label2id={k: v for k, v in label2id.items()},
)

# ======================
# Custom Trainer: class-weighted CE + weighted sampler
# ======================
class BalancedTrainer(Trainer):
    def __init__(self, *args, class_weights=None, train_sampler=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._class_weights = (
            torch.tensor(class_weights, dtype=torch.float32) if class_weights is not None else None
        )
        self._train_sampler = train_sampler

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels").long()
        outputs = model(**inputs)
        logits = outputs.logits
        if self._class_weights is not None:
            cw = self._class_weights.to(logits.device)
            loss_fct = CrossEntropyLoss(weight=cw)
        else:
            loss_fct = CrossEntropyLoss()
        loss = loss_fct(logits.view(-1, model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss

    def get_train_dataloader(self):
        if self.train_dataset is None:
            raise ValueError("Training requires a train_dataset.")
        if self._train_sampler is None:
            return super().get_train_dataloader()
        return DataLoader(
            self.train_dataset,
            batch_size=self.args.per_device_train_batch_size,
            sampler=self._train_sampler,
            collate_fn=self.data_collator,
            drop_last=self.args.dataloader_drop_last,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
        )

# ======================
# Metrics
# ======================
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "f1_weighted": float(f1_score(labels, preds, average="weighted")),
    }

# ======================
# Training args  (NOTE: eval_strategy is correct for 4.56.x)
# ======================
training_args = TrainingArguments(
    output_dir=OUT_DIR,
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    num_train_epochs=EPOCHS,
    weight_decay=0.01,
    logging_dir="logs",
    logging_steps=50,
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="f1_weighted",
)

trainer = BalancedTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    tokenizer=tokenizer,              # deprecation warning is fine
    compute_metrics=compute_metrics,
    class_weights=class_weights,      # static, global
    train_sampler=sampler,            # balanced batches
)

# ======================
# Train
# ======================
trainer.train()

# ======================
# Test evaluation
# ======================
res = trainer.predict(test_dataset)
preds = np.argmax(res.predictions, axis=-1)
labels = res.label_ids
print("Test metrics:", compute_metrics((res.predictions, labels)))
print("\nClassification report:\n")
print(classification_report(labels, preds, target_names=EMOTIONS))

# ======================
# Save final
# ======================
trainer.save_model(os.path.join(OUT_DIR, "final"))
tokenizer.save_pretrained(os.path.join(OUT_DIR, "final"))
with open(os.path.join(OUT_DIR, "final", "label_mapping.json"), "w") as f:
    json.dump({"id2label": id2label, "label2id": label2id}, f, indent=2)

print("\n✅ Training complete. Model saved to:", os.path.join(OUT_DIR, "final"))

