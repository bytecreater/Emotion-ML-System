# 🧠 Emotion-Aware Recommendation System

## 📌 Overview

This project builds an intelligent system that:

* Understands user emotions from journal text
* Predicts emotional intensity
* Generates context-aware recommendations
* Handles uncertainty to avoid unsafe suggestions

---

## ⚙️ Approach

### 1. Text Understanding

* Used **Sentence Transformers (all-MiniLM-L6-v2)** for semantic embeddings
* Captures meaning from messy real-world text

### 2. Metadata Integration

Additional contextual signals:

* Sleep hours
* Stress level
* Energy level
* Time of day
* Previous mood
* Face emotion hint

These are processed using:

* Imputation (missing values)
* Standard scaling
* One-hot encoding

---

### 3. Feature Engineering

* Text embeddings + structured metadata combined
* Feature weighting applied:

  * 70% text
  * 30% metadata
* Added:

  * `text_length`
  * `mood_shift` (interaction feature)

---

### 4. Modeling

#### Emotion Classification

* Model: XGBoost Classifier
* Output: Emotional state

#### Intensity Prediction

* Model: XGBoost Regressor
* Output: Intensity (1–5)

---

### 5. Uncertainty Handling

* Used prediction probabilities
* Confidence = max class probability
* If confidence < 0.55 → marked as uncertain

---

### 6. Decision System (Key Component)

* Converts predictions into actionable recommendations
* Uses:

  * Emotion
  * Intensity
  * Confidence

### Example:

| Emotion     | Intensity | Action        |
| ----------- | --------- | --------------|
| overwhelmed | high      | box_breathing |
| calm        | any       | deep_work     |
| restless    | medium    | movement      |

---

## 📊 Output Format

```csv
id, predicted_state, predicted_intensity, confidence, uncertain_flag, what_to_do, when_to_do
```

---

## 🚀 How to Run

```bash
pip install -r requirements.txt
python model.py
```

---

## 🧠 Key Highlights

* Combines NLP + structured data
* Uncertainty-aware decision making
* Product-oriented output (not just predictions)
* Efficient pipeline with caching

---

## 🔮 Future Improvements

* Fine-tuned transformer model
* Personalized recommendations per user
* Reinforcement learning for feedback loop
