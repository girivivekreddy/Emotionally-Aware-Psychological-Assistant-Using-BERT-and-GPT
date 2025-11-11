import torch
from transformers import RobertaTokenizer, RobertaForSequenceClassification
from openai import OpenAI

# === CONFIGURATION ===
OPENROUTER_API_KEY = "API KEY HERE"  # replace with your actual key
MODEL_PATH = "models/roberta-emotion/final_augmented"  # or final_balanced_dataset
OPENROUTER_MODEL = "openrouter/polaris-alpha"

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_API_KEY,
)

EXTRA_HEADERS = {
    "HTTP-Referer": "http://localhost",
    "X-Title": "Emotionally Aware Assistant",
}

# === LOAD EMOTION MODEL ===
print(f"Loading RoBERTa emotion classifier from {MODEL_PATH}...")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = RobertaTokenizer.from_pretrained(MODEL_PATH)
model = RobertaForSequenceClassification.from_pretrained(MODEL_PATH).to(device).eval()

# Label mapping
EMOTION_LABELS = {
    0: "anger",
    1: "fear",
    2: "joy",
    3: "neutral",
    4: "sadness",
    5: "surprise",
}

# === EMOTION DETECTION ===
def predict_emotion(text: str):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=1)
        pred = torch.argmax(probs, dim=1).item()
        confidence = probs[0][pred].item()

    emotion = EMOTION_LABELS[pred]
    return emotion, confidence


# === OPENROUTER CHAT ===
def ask_openrouter(prompt: str):
    completion = client.chat.completions.create(
        model=OPENROUTER_MODEL,
        extra_headers=EXTRA_HEADERS,
        messages=[
            {"role": "system", "content": "You are an emotionally intelligent, empathetic assistant."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.7,
        max_tokens=250,
    )
    return completion.choices[0].message.content.strip()


# === MAIN CHAT LOOP ===
def chat():
    print("\n🧠 Emotionally Aware Chat Assistant (Polaris-Alpha via OpenRouter)")
    print("Ctrl+C to exit.\n")

    while True:
        try:
            user_input = input("You: ").strip()
            if not user_input:
                continue

            # Predict emotion
            emotion, conf = predict_emotion(user_input)
            print(f"[Detected emotion: {emotion} ({conf:.2f})]")

            # Build prompt
            prompt = (
                f"The user expressed the emotion '{emotion}'. "
                f"Respond empathetically and conversationally.\n\n"
                f"User: {user_input}\nAssistant:"
            )

            # Get response from OpenRouter
            reply = ask_openrouter(prompt)
            print(f"Assistant: {reply}\n")

        except KeyboardInterrupt:
            print("\nSession ended.")
            break
        except Exception as e:
            print(f"[Error] {e}")


if __name__ == "__main__":
    chat()
