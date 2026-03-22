import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.preprocessing import LabelEncoder
import pickle

from preprocess import load_and_preprocess_data


# -------------------------------
# 🧠 Decision System 
# -------------------------------
def recommend_action(emotion, intensity, confidence, stress=None, energy=None, time_of_day=None):

    # 🔹 Uncertain → safe fallback
    if confidence < 0.55:
        if emotion == "overwhelmed":
            return "pause", "now"
        elif emotion == "restless":
            return "movement", "now"
        elif emotion == "calm":
            return "rest", "later_today"
        elif intensity >= 4:
            return "box_breathing", "now"
        else:
            return "grounding", "within_15_min"

    # 🔹 High confidence

    if emotion == "focused":
        if intensity >= 4:
            return "deep_work", "now"
        else:
            return "light_planning", "tomorrow_morning"

    elif emotion == "calm":
        return "rest", "later_today"

    elif emotion == "restless":
        return "movement", "now"

    elif emotion == "overwhelmed":
        return "box_breathing", "now"

    elif emotion == "mixed":
        return "journaling", "within_15_min"

    return "pause", "later_today"

# -------------------------------
# 🚀 Main Pipeline
# -------------------------------
def train_and_predict(train_path="train.csv", test_path="test.csv"):
    print("--- 1. Loading and Preprocessing Training Data ---")

    X_train, y_emotion, y_intensity, preprocessor, emb_scaler = load_and_preprocess_data(
        train_path, is_train=True, cache_prefix="train"
    )

    # Encode labels
    print("\nEncoding target labels...")
    label_encoder = LabelEncoder()
    y_emotion_encoded = label_encoder.fit_transform(y_emotion)

    print(f"Detected emotional states: {label_encoder.classes_}")

    print("\n--- 2. Training Models ---")

    # Emotion Classifier
    emotion_model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=42,
        eval_metric='mlogloss'
    )
    emotion_model.fit(X_train, y_emotion_encoded)

    # Intensity Regressor
    intensity_model = xgb.XGBRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=42
    )
    intensity_model.fit(X_train, y_intensity)

    print("\n--- 3. Processing Test Data ---")

    X_test, test_ids = load_and_preprocess_data(
        test_path,
        is_train=False,
        preprocessor=preprocessor,
        embedding_scaler=emb_scaler,
        cache_prefix="test"
    )

    print("\n--- 4. Predictions + Uncertainty ---")

    # Emotion prediction
    pred_emotion_encoded = emotion_model.predict(X_test)
    predicted_states = label_encoder.inverse_transform(pred_emotion_encoded)

    # Probabilities
    probabilities = emotion_model.predict_proba(X_test)
    confidence_scores = np.max(probabilities, axis=1)

    # Uncertainty flag
    uncertain_flags = (confidence_scores < 0.55).astype(int)

    # Intensity prediction
    predicted_intensity_raw = intensity_model.predict(X_test)
    predicted_intensities = np.clip(np.round(predicted_intensity_raw), 1, 5).astype(int)

    print("\n--- 5. Decision Layer (KEY PART) ---")

    actions = []
    timings = []

    for emo, inten, conf in zip(predicted_states, predicted_intensities, confidence_scores):
        act, when = recommend_action(emo, inten, conf)
        actions.append(act)
        timings.append(when)

    print("\n--- 6. Creating Final Output ---")

    results_df = pd.DataFrame({
        'id': test_ids,
        'predicted_state': predicted_states,
        'predicted_intensity': predicted_intensities,
        'confidence': np.round(confidence_scores, 3),
        'uncertain_flag': uncertain_flags,
        'what_to_do': actions,
        'when_to_do': timings
    })

    # Save predictions
    results_df.to_csv("predictions.csv", index=False)
    print("Saved predictions.csv ✅")

    # Save pipeline
    with open("pipeline_objects.pkl", "wb") as f:
        pickle.dump({
            "emotion_model": emotion_model,
            "intensity_model": intensity_model,
            "label_encoder": label_encoder,
            "preprocessor": preprocessor,
            "emb_scaler": emb_scaler
        }, f)

    print("\nEverything completed successfully 🚀")

    return results_df


# -------------------------------
# Run
# -------------------------------
if __name__ == "__main__":
    results = train_and_predict("train.csv", "test.csv")
    print(results.head())