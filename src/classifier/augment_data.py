import os
import random
import pandas as pd
from nltk.corpus import wordnet
from tqdm import tqdm
from transformers import pipeline
import torch

# =====================================================
# CONFIG
# =====================================================
INPUT_PATH = "data/processed/goemotions_train_clean.csv"
OUTPUT_PATH = "data/processed/goemotions_train_augmented.csv"
AUG_PER_SAMPLE = 2          # how many new records per original sample
MIN_SIMILARITY = 0.8        # semantic filter threshold
DEVICE = 0 if torch.cuda.is_available() else -1

# =====================================================
# LOAD ORIGINAL DATA
# =====================================================
df = pd.read_csv(INPUT_PATH)
df = df.dropna(subset=["text", "label"]).reset_index(drop=True)

# =====================================================
# INITIALIZE PIPELINES
# =====================================================
print("Loading paraphraser model (T5-base)...")
paraphraser = pipeline("text2text-generation", model="Vamsi/T5_Paraphrase_Paws", device=DEVICE)

print("Loading sentence similarity model...")
similarity_model = pipeline("feature-extraction", model="sentence-transformers/all-MiniLM-L6-v2", device=DEVICE)

# =====================================================
# UTILITIES
# =====================================================
def get_synonym(word):
    synsets = wordnet.synsets(word)
    if not synsets:
        return None
    lemmas = [lemma.name().replace("_", " ") for lemma in synsets[0].lemmas() if lemma.name().lower() != word.lower()]
    return random.choice(lemmas) if lemmas else None


def synonym_replacement(text):
    words = text.split()
    if not words:
        return text
    idx = random.randint(0, len(words)-1)
    synonym = get_synonym(words[idx])
    if synonym:
        words[idx] = synonym
    return " ".join(words)


def cosine_similarity(vec1, vec2):
    import numpy as np
    v1, v2 = np.array(vec1), np.array(vec2)
    return float((v1 @ v2.T) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9))


def sentence_embedding(sentence):
    import numpy as np
    emb = similarity_model(sentence)[0][0]
    return emb


def augment_text(text):
    results = []

    # 1️⃣ synonym replacement
    results.append(synonym_replacement(text))

    # 2️⃣ paraphrasing
    para = paraphraser(f"paraphrase: {text}", max_length=60, num_return_sequences=1, temperature=0.9)[0]["generated_text"]
    results.append(para)

    random.shuffle(results)
    return results[:AUG_PER_SAMPLE]


# =====================================================
# AUGMENT LOOP
# =====================================================
augmented = []
for _, row in tqdm(df.iterrows(), total=len(df)):
    text, label = row["text"], row["label"]
    try:
        new_texts = augment_text(text)
        orig_emb = sentence_embedding(text)
        for new_t in new_texts:
            new_emb = sentence_embedding(new_t)
            sim = cosine_similarity(orig_emb, new_emb)
            if sim >= MIN_SIMILARITY:
                augmented.append({"text": new_t.strip(), "label": label})
    except Exception as e:
        continue

aug_df = pd.DataFrame(augmented)
final_df = pd.concat([df, aug_df], ignore_index=True)

# =====================================================
# SAVE
# =====================================================
final_df.to_csv(OUTPUT_PATH, index=False)
print(f"\n✅ Augmentation complete. Saved {len(final_df)} samples -> {OUTPUT_PATH}")
