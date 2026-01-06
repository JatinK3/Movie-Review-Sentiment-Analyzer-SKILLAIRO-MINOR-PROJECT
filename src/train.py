import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
try:
    # Try importing as module (when run from app.py)
    from src.preprocess import TextPreprocessor
except ImportError:
    # Fallback for standalone run
    from preprocess import TextPreprocessor
import os

def train_model(df, progress_callback=None):
    """
    Trains the model on the provided DataFrame.
    DataFrame must have 'review' and 'sentiment' columns.
    """
    if 'review' not in df.columns or 'sentiment' not in df.columns:
        raise ValueError("Dataset must contain 'review' and 'sentiment' columns.")

    if progress_callback: progress_callback(0.1, "Preprocessing Text...")
    
    preprocessor = TextPreprocessor()
    df['cleaned_review'] = df['review'].astype(str).apply(preprocessor.clean_text)

    if progress_callback: progress_callback(0.4, "Vectorizing...")
    
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
    X = vectorizer.fit_transform(df['cleaned_review'])
    
    # Robust mapping: Lowercase and strip
    y = df['sentiment'].astype(str).str.lower().str.strip().map({'positive': 1, 'negative': 0})
    
    # Drop rows where label mapping failed (e.g. if dataset has 'neutral' or numbers)
    if y.isnull().any():
        print(f"Warning: Dropped {y.isnull().sum()} rows with unknown sentiment labels.")
        X = X[~y.isnull()]
        y = y.dropna()

    if len(y) == 0:
        raise ValueError("No valid 'positive'/'negative' labels found in 'sentiment' column.")

    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    if progress_callback: progress_callback(0.6, "Training Model...")
    
    model = LogisticRegression()
    model.fit(X_train, y_train)

    # Evaluate
    if progress_callback: progress_callback(0.8, "Evaluating...")
    
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)

    # Save
    if progress_callback: progress_callback(0.9, "Saving Artifacts...")
    
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/sentiment_model.pkl")
    joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")
    
    if progress_callback: progress_callback(1.0, "Done!")
    
    return acc

if __name__ == "__main__":
    if os.path.exists("IMDB_Dataset.csv"):
        df_load = pd.read_csv("IMDB_Dataset.csv")
        acc = train_model(df_load)
        print(f"Accuracy: {acc}")

