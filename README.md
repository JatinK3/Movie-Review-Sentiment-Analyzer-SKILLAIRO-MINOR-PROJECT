# 🎬 Movie Review Sentiment Analyzer (AI-Powered)

![Status](https://img.shields.io/badge/Status-Completed-success)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)
![Sklearn](https://img.shields.io/badge/ML-Scikit--learn-orange)

## 📖 Overview
The **Movie Review Sentiment Analyzer** is an interactive web application that uses Natural Language Processing (NLP) and Machine Learning to classify movie reviews as **Positive** 😊 or **Negative** 😡.

Unlike black-box models, this system offers **AI Explainability**, highlighting exactly *why* a review was classified a certain way by identifying key positive and negative words.

## 🚀 Key Features
-   **⚡ Real-Time Analysis**: Instant classification of user-typed reviews.
-   **🔍 AI Explainability**: Highlights **Positive** words in Green and **Negative** words in Red to show the model's reasoning.
-   **🧠 Online Training**: Upload any labeled dataset (CSV) directly in the sidebar to retrain the model on new data.
-   **☁️ Word Cloud Visualization**: Visualize the most frequent words in your training dataset.
-   **🛠️ Modular Design**: Built with a production-ready folder structure (`src/`, `models/`).

## 🛠️ Tech Stack
-   **Language**: Python
-   **Web Framework**: Streamlit
-   **ML Library**: Scikit-Learn (Logistic Regression + TF-IDF)
-   **NLP**: NLTK (Lemmatization, Stopword Removal)
-   **Visualization**: Matplotlib, WordCloud

## 📂 Project Structure
```
Sentiment-Analysis/
├── app.py                 # Main Streamlit Application
├── requirements.txt       # Project Dependencies
├── models/                # Saved ML Models (.pkl)
│   ├── sentiment_model.pkl
│   └── tfidf_vectorizer.pkl
├── src/                   # Source Code
│   ├── preprocess.py      # Text Cleaning Logic
│   └── train.py           # Model Training Script
└── IMDB_Dataset.csv       # Training Data (Ignored in Git)
```

## ⚙️ Installation & Setup

1.  **Clone the Repository** (if applicable) or download the source.

2.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the Application**:
    ```bash
    streamlit run app.py
    ```

4.  **Train the Model** (First Run Only):
    -   The app needs a trained model to work.
    -   Upload the `IMDB_Dataset.csv` in the **Sidebar**.
    -   Click **"Train Model 🛠️"**.
    -   Once done, the app will auto-refresh and be ready for use!

## 🧪 How to Use
1.  **Type a Review**: Enter text in the main text box (e.g., "The screenplay was dull but the visuals were nice").
2.  **Sample Buttons**: Click "Positive Sample" or "Negative Sample" to quickly test.
3.  **Analyze**: Click the button to see the Sentiment Prediction, Confidence Score, and Explained Text.

## 🔮 Future Enhancements
-   Support for multi-class classification (Positive, Negative, Neutral).
-   Deep Learning integration (LSTM/BERT) for higher accuracy.
-   Deployment to Streamlit Cloud.

---
**Developed for Minor Project Submission.**
