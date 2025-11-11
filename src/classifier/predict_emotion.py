import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Path to your best trained model
MODEL_PATH = "models/roberta-emotion/final_augmented"

# Emotion label order — must match your training order
LABELS = ["anger", "fear", "joy", "neutral", "sadness", "surprise"]

# Load tokenizer & model
print("Loading model from:", MODEL_PATH)
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
model.eval()

@torch.no_grad()
def predict_emotion(text: str):
    """Predict emotion label and confidence for given input text."""
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    outputs = model(**inputs)
    probs = F.softmax(outputs.logits, dim=-1)
    pred_idx = torch.argmax(probs, dim=-1).item()
    emotion = LABELS[pred_idx]
    confidence = float(probs[0][pred_idx])
    return emotion, confidence

# Quick check
if __name__ == "__main__":
    texts = [
        "I'm really happy with how things turned out today!",
        "I feel so lonely and depressed right now.",
        "That made me angry!",
        "I'm anxious about tomorrow's results.",
        "I don't care anymore.",
        "I dont think i can pass in exam",
        "I dont want to talk to anyone. Leave me alone",
    ]
    for t in texts:
        emotion, conf = predict_emotion(t)
        print(f"{t} → {emotion} ({conf:.3f})")
