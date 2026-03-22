import pandas as pd
import numpy as np
import pickle
from preprocess import load_and_preprocess_data

print("Evaluating model to find failure cases...")

# 1. Load the data and the saved models
X_train, y_emotion_true, _, _, _ = load_and_preprocess_data("train.csv", is_train=True)
df_train = pd.read_csv("train.csv")

with open("pipeline_objects.pkl", "rb") as f:
    objects = pickle.load(f)
    emotion_model = objects["emotion_model"]
    label_encoder = objects["label_encoder"]

# 2. Make predictions on the training set
y_pred_encoded = emotion_model.predict(X_train)
y_pred_labels = label_encoder.inverse_transform(y_pred_encoded)

# 3. Find the errors
df_train['predicted_emotion'] = y_pred_labels
errors = df_train[df_train['emotional_state'] != df_train['predicted_emotion']]

print(f"\nFound {len(errors)} total misclassifications.")
print("Here are 10 failure cases for your ERROR_ANALYSIS.md:\n")

# 4. Display 10 random errors
sample_errors = errors[['journal_text', 'emotional_state', 'predicted_emotion', 'stress_level', 'energy_level']].head(10)

for index, row in sample_errors.iterrows():
    print(f"Text: '{row['journal_text']}'")
    print(f"True State: {row['emotional_state']} | Model Guessed: {row['predicted_emotion']}")
    print(f"Metadata -> Stress: {row['stress_level']}, Energy: {row['energy_level']}")
    print("-" * 50)