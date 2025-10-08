import pandas as pd
from sklearn.preprocessing import LabelEncoder
from src.classifier.dataset_utils import EmotionDataset, tokenizer

# Load data
train_df = pd.read_csv("data/processed/goemotions_train.csv")

# Encode labels (convert from string → int)
le = LabelEncoder()
train_df["label"] = le.fit_transform(train_df["label"])

# Build dataset
dataset = EmotionDataset(train_df, tokenizer)
batch = dataset[0]

print("Keys:", batch.keys())
for k, v in batch.items():
    print(k, v.shape, v.dtype)

