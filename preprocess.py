import os
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# -------------------------------
# Load model ONCE (important)
# -------------------------------
print("Loading embedding model...")
embedder = SentenceTransformer('all-MiniLM-L6-v2')

# -------------------------------
# Main Function
# -------------------------------
def load_and_preprocess_data(filepath, is_train=True,
                             preprocessor=None,
                             embedding_scaler=None,
                             cache_prefix="train"):
    """
    Loads dataset, generates embeddings, processes metadata,
    and returns combined feature matrix.
    """

    print(f"\nLoading data from {filepath}...")
    df = pd.read_csv(filepath)

    # -------------------------------
    # 1. Handle Missing Text
    # -------------------------------
    df['journal_text'] = df['journal_text'].fillna("")

    # -------------------------------
    # 2. Feature Engineering
    # -------------------------------
    df['text_length'] = df['journal_text'].apply(len)

    # Interaction feature
    df['mood_shift'] = (
        df['previous_day_mood'].astype(str) + "_" +
        df['face_emotion_hint'].astype(str)
    )

    # -------------------------------
    # 3. Text Embeddings (with caching)
    # -------------------------------
    cache_file = f"{cache_prefix}_embeddings.npy"

    if os.path.exists(cache_file):
        print("Loading cached embeddings...")
        text_embeddings = np.load(cache_file)
    else:
        print("Generating text embeddings...")
        text_embeddings = embedder.encode(
            df['journal_text'].tolist(),
            show_progress_bar=True,
            normalize_embeddings=True
        )
        np.save(cache_file, text_embeddings)

    # -------------------------------
    # 4. Scale Embeddings
    # -------------------------------
    if is_train:
        embedding_scaler = StandardScaler()
        text_embeddings = embedding_scaler.fit_transform(text_embeddings)
    else:
        text_embeddings = embedding_scaler.transform(text_embeddings)

    # -------------------------------
    # 5. Metadata Processing
    # -------------------------------
    numeric_features = [
        'duration_min',
        'sleep_hours',
        'energy_level',
        'stress_level',
        'text_length'
    ]

    categorical_features = [
        'ambience_type',
        'time_of_day',
        'previous_day_mood',
        'face_emotion_hint',
        'mood_shift'
    ]

    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    if is_train:
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numeric_features),
                ('cat', categorical_transformer, categorical_features)
            ]
        )
        metadata_features = preprocessor.fit_transform(df)
    else:
        metadata_features = preprocessor.transform(df)

    # -------------------------------
    # 6. Combine Features (Weighted)
    # -------------------------------
    X = np.hstack((
        0.7 * text_embeddings,
        0.3 * metadata_features
    ))

    print(f"Final feature matrix shape: {X.shape}")

    # -------------------------------
    # 7. Return
    # -------------------------------
    if is_train:
        y_emotion = df['emotional_state'].values
        y_intensity = df['intensity'].values

        return X, y_emotion, y_intensity, preprocessor, embedding_scaler
    else:
        return X, df['id']


# -------------------------------
# Test Block
# -------------------------------
if __name__ == "__main__":
    print("Pipeline ready 🚀")

    # Example usage:
    # X_train, y_emotion, y_intensity, preprocessor, emb_scaler = \
    #     load_and_preprocess_data("train.csv", is_train=True)

    # X_test, ids = load_and_preprocess_data(
    #     "test.csv",
    #     is_train=False,
    #     preprocessor=preprocessor,
    #     embedding_scaler=emb_scaler,
    #     cache_prefix="test"
    # )