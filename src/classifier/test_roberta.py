import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch.nn.functional as F

# =====================================================
# LOAD MODEL
# =====================================================
MODEL_DIR = "models/roberta-emotion/final"
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()

id2label = {
    0: "anger",
    1: "fear",
    2: "joy",
    3: "neutral",
    4: "sadness",
    5: "surprise"
}

# =====================================================
# TEST SENTENCES
# =====================================================
texts = [
    "I'm really happy with how things turned out today!",
    "I feel so lonely and depressed right now.",
    "That made me angry!",
    "I'm anxious about tomorrow's results.",
    "I don't care anymore.",
    "Wow, that’s completely unexpected!",
    "I'm terrified of what could happen next.",
    "I’m grateful for your help, thank you so much!",
    "Nothing matters to me anymore.",
    "This is the best day of my life!"
]

for text in texts:
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = F.softmax(outputs.logits, dim=-1)
        conf, pred = torch.max(probs, dim=1)

    label = id2label[pred.item()]
    print(f"{text} -> {label} ({conf.item():.3f})")
