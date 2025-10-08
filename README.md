# Emotionally Aware Psychological Assistant Using BERT and GPT

This project implements an **emotion detection model** that classifies human text into emotional categories using advanced transformer-based models — **BERT** and **RoBERTa**.  
The goal is to build an emotionally aware system that can understand the affective state of a person and respond empathetically in downstream tasks such as chatbots or therapy assistants.

---

## 🧩 Project Overview

- **Dataset:** Google GoEmotions (cleaned and reduced to 6 major emotions)
- **Model:** Fine-tuned `roberta-base` transformer
- **Final Accuracy:** **~69.4% (Weighted F1: 0.69)** on 6-emotion classification
- **Emotions:**  
  `joy`, `sadness`, `anger`, `fear`, `surprise`, `neutral`
- **Languages/Frameworks:** Python, PyTorch, Hugging Face Transformers

---

## 🧠 Key Problems & Solutions

| Problem | Description | Solution |
|----------|--------------|-----------|
| **Messy raw dataset** | The GoEmotions dataset contained inconsistent quoting, triple quotes, and stray characters. | Implemented a custom `clean_data.py` parser using regex and normalization. |
| **Too many emotion classes (28)** | The model struggled to generalize across 28 fine-grained emotions. | Simplified to **6 core emotions** — Joy, Sadness, Anger, Fear, Surprise, Neutral — improving accuracy and interpretability. |
| **Data imbalance** | The “neutral” class dominated the dataset, reducing F1-scores for minor classes. | Added dynamic **weighted loss (CrossEntropyLoss)** and **class rebalancing** in training. |
| **Overfitting / Low recall** | Initial BERT runs overfitted quickly due to small sample size per emotion. | Switched to **RoBERTa-base**, added **weight decay**, **dropout**, and **6-epoch schedule** with learning rate decay. |
| **Limited data** | 32k samples wasn’t sufficient for generalization. | Created an **augmentation pipeline (`augment_data.py`)** using a **T5 paraphraser model**, expanding to ~90k+ examples. |
| **Transformer tokenizer issues** | Hugging Face version conflicts and missing `protobuf` / `tiktoken`. | Installed dependencies explicitly: `pip install tiktoken protobuf transformers==4.40.2`. |
| **Model size / GitHub push** | Git rejected model weights (>100MB). | Excluded via `.gitignore`, recommended **Git LFS** or **Hugging Face Hub** for model hosting. |

---

## ⚙️ Project Structure

Emotionally-Aware-Psychological-Assistant-Using-BERT-and-GPT/

│

├── src/

│ └── classifier/

│ ├── clean_data.py # Cleans and normalizes GoEmotions dataset

│ ├── train_bert.py # BERT-based model training script

│ ├── train_roberta_balanced.py # RoBERTa training with balanced weights

│ ├── test_model.py # Model inference script

│ ├── augment_data.py # Data augmentation (T5 paraphrasing)

│

├── data/

│ └── processed/

│ ├── goemotions_train_clean.csv

│ ├── goemotions_validation_clean.csv

│ ├── goemotions_test_clean.csv

│

├── models/

│ └── roberta-emotion/

│ └── final_augmented/ # Trained RoBERTa model (excluded from repo)

│

├── logs/ # Training logs (excluded via .gitignore)

├── requirements.txt

└── README.md

## 🧪 How to Run

Follow these steps to set up, train, and test the emotion classification model.

---

### 1️⃣ Setup Environment

```bash
# Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```
### 2️⃣ Clean and Prepare Dataset
```bash
# This step cleans the GoEmotions dataset and reduces it to six primary emotions
python3 src/classifier/clean_data.py
```
### 4️⃣ Train the Model (RoBERTa)
```bash
python3 src/classifier/train_roberta_balanced.py
```
### 5️⃣ Test the Model
```bash
#Run the trained model on example sentences or test dataset to evaluate performance.
python3 src/classifier/test_model.py

#Example Output:
I'm really happy with how things turned out today! -> joy (0.986)
I feel so lonely and depressed right now. -> sadness (0.999)
That made me angry! -> anger (0.988)
I'm anxious about tomorrow's results. -> fear (1.000)
Wow, that’s completely unexpected! -> surprise (0.991)
```

## 📊 Final Metrics
| Metric       | Value                              |
| ------------ | ---------------------------------- |
| Accuracy     | **69.4%**                          |
| Weighted F1  | **0.69**                           |
| Epochs       | 6                                  |
| Model        | `roberta-base`                     |
| Dataset Size | ~90,000 records after augmentation |

## 🧰 Technologies Used

Python 3.12
PyTorch 2.x
Transformers (Hugging Face)
Scikit-learn
Pandas
T5-base paraphraser
RoBERTa-base (Fine-tuned)
