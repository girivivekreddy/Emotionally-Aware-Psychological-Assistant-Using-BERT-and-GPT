import torch
import streamlit as st
from transformers import RobertaTokenizer, RobertaForSequenceClassification
from openai import OpenAI

# === CONFIG ===
OPENROUTER_API_KEY = "OPENROUTER API KEY HERE"   # replace with your actual key
MODEL_PATH = "models/roberta-emotion/final_augmented"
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
@st.cache_resource
def load_emotion_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = RobertaTokenizer.from_pretrained(MODEL_PATH)
    model = RobertaForSequenceClassification.from_pretrained(MODEL_PATH).to(device).eval()
    labels = {
        0: "anger",
        1: "fear",
        2: "joy",
        3: "neutral",
        4: "sadness",
        5: "surprise",
    }
    return tokenizer, model, labels, device

tokenizer, model, EMOTION_LABELS, device = load_emotion_model()

# === EMOTION PREDICTION ===
def predict_emotion(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=1)
        pred = torch.argmax(probs, dim=1).item()
        confidence = probs[0][pred].item()

    return EMOTION_LABELS[pred], confidence


# === CHAT FUNCTION ===
def ask_openrouter(prompt):
    completion = client.chat.completions.create(
        model=OPENROUTER_MODEL,
        extra_headers=EXTRA_HEADERS,
        messages=[
            {"role": "system", "content": "You are an emotionally intelligent assistant."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.7,
        max_tokens=250,
    )
    return completion.choices[0].message.content.strip()


# === STREAMLIT UI ===
st.set_page_config(page_title="Emotionally Aware Assistant", page_icon="🧠", layout="centered")

st.title("🧠 Emotionally Aware Chat Assistant")
st.caption("RoBERTa for emotion + Polaris-Alpha for responses (via OpenRouter)")

if "history" not in st.session_state:
    st.session_state["history"] = []

user_input = st.text_area("Your message:", placeholder="Type how you feel...", height=100)

if st.button("Send") and user_input.strip():
    emotion, conf = predict_emotion(user_input)
    st.write(f"**Detected Emotion:** {emotion} ({conf:.2f})")

    prompt = (
        f"The user expressed the emotion '{emotion}'. "
        f"Respond empathetically and conversationally.\n\n"
        f"User: {user_input}\nAssistant:"
    )

    with st.spinner("Thinking..."):
        reply = ask_openrouter(prompt)

    st.session_state.history.append((user_input, emotion, reply))

# Display chat history
if st.session_state["history"]:
    st.markdown("### Conversation")
    for user_text, emotion, reply in reversed(st.session_state["history"]):
        st.markdown(f"**You ({emotion})**: {user_text}")
        st.markdown(f"**Assistant:** {reply}")
        st.markdown("---")
