import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import json

# =====================================================
# LOAD MODEL + TOKENIZER
# =====================================================
MODEL_PATH = "models/roberta-emotion/final_augmented"
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
model.eval()

# =====================================================
# LOAD LABEL MAP
# =====================================================
with open("data/processed/label_mapping.json") as f:
    mapping = json.load(f)

id2label = {int(k): v for k, v in mapping["id2label"].items()}

# =====================================================
# PREDICT FUNCTION
# =====================================================
def predict_emotion(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        top_prob, top_label = torch.max(probs, dim=1)
    label_name = id2label[top_label.item()]
    return label_name, float(top_prob)

# =====================================================
# INTERACTIVE TEST
# =====================================================
examples = [
    "I'm really happy with how things turned out today!",
    "I feel so lonely and depressed right now.",
    "That made me angry!",
    "I'm anxious about tomorrow's results.",
    "I don't care anymore.",
    "Wow, that’s completely unexpected!",
    "i dont want to go with you.",
    "i love you.",
    "i dont want to talk with anyone",
    "leave me alone",
    "i want to spend some time alone",
    "my exam didnt go well",
    "i failed in my exam"
]

for text in examples:
    label, prob = predict_emotion(text)
    print(f"{text} -> {label} ({prob:.3f})")

