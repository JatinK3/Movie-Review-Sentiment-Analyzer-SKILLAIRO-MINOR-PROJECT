import streamlit as st
import joblib
import pandas as pd
import time
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from src.preprocess import TextPreprocessor
from src.train import train_model

# Page Config
st.set_page_config(page_title="Movie Sentiment AI", page_icon="🎬", layout="wide")

# Custom CSS
st.markdown("""
<style>
    .stTextArea textarea { font-size: 16px; }
    .main_title { text-align: center; color: #FF4B4B; }
    .highlight-pos { background-color: #d4edda; color: #155724; padding: 2px 5px; border-radius: 4px; font-weight: bold; }
    .highlight-neg { background-color: #f8d7da; color: #721c24; padding: 2px 5px; border-radius: 4px; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

st.markdown("<h1 class='main_title'>🎬 Movie Review Sentiment Analyzer</h1>", unsafe_allow_html=True)

# --- Sidebar: Training Section ---
st.sidebar.header("🧠 Model Training")
st.sidebar.info("⚠️ **Constraint**: CSV must have columns `review` (text) and `sentiment` ('positive'/'negative').")
uploaded_dataset = st.sidebar.file_uploader("Upload Dataset (CSV)", type=["csv"])

if uploaded_dataset:
    try:
        df = pd.read_csv(uploaded_dataset)
        st.sidebar.success(f"Loaded {len(df)} rows.")
        
        # Word Cloud
        if st.sidebar.checkbox("Show Word Cloud ☁️"):
            st.sidebar.markdown("### Most Frequent Words")
            all_text = " ".join(df['review'].astype(str).tolist())
            wordcloud = WordCloud(width=800, height=400, background_color='white').generate(all_text)
            fig, ax = plt.subplots()
            ax.imshow(wordcloud, interpolation='bilinear')
            ax.axis('off')
            st.sidebar.pyplot(fig)

        if st.sidebar.button("Train Model 🛠️"):
            progress_bar = st.sidebar.progress(0, text="Starting...")
            
            def update_progress(p, text):
                progress_bar.progress(p, text=text)
            
            accuracy = train_model(df, progress_callback=update_progress)
            
            st.sidebar.success(f"Training Complete! Accuracy: {accuracy:.2%}")
            st.cache_resource.clear()
            time.sleep(1)
            st.rerun()
            
    except Exception as e:
        st.sidebar.error(f"Error: {e}")

st.sidebar.markdown("---")
st.sidebar.info("Upload 'IMDB_Dataset.csv' to retrain.")


# --- Main App: Inference ---

# Load Model
@st.cache_resource
def load_pipeline():
    try:
        model = joblib.load("models/sentiment_model.pkl")
        vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
        return model, vectorizer
    except FileNotFoundError:
        return None, None

model, vectorizer = load_pipeline()
preprocessor = TextPreprocessor()

if model is None:
    st.warning("⚠️ No model found. Please upload a dataset in the sidebar and train one!")
else:
    # Helper: Analyze Function
    def analyze_review(text):
        cleaned_text = preprocessor.clean_text(text)
        input_vector = vectorizer.transform([cleaned_text])
        prediction = model.predict(input_vector)[0]
        proba = model.predict_proba(input_vector)[0]
        confidence = max(proba) * 100
        label = "Positive" if prediction == 1 else "Negative"
        return label, confidence, cleaned_text

    # Helper: Explainability
    def explain_text(text, cleaned_text):
        feature_names = vectorizer.get_feature_names_out()
        coefs = model.coef_[0]
        word_coef_map = {word: coef for word, coef in zip(feature_names, coefs)}
        
        words = text.split()
        highlighted_text = []
        
        for word in words:
            clean_word = preprocessor.clean_text(word)
            score = word_coef_map.get(clean_word, 0)
            
            if score > 0.5: 
                highlighted_text.append(f'<span class="highlight-pos">{word}</span>')
            elif score < -0.5: 
                highlighted_text.append(f'<span class="highlight-neg">{word}</span>')
            else:
                highlighted_text.append(word)
                
        return " ".join(highlighted_text)

    # Sample Reviews
    col1, col2, col3 = st.columns(3)
    sample_text = ""
    
    if col1.button("😎 Positive Sample"):
        sample_text = "This movie was absolutely fantastic! The acting was great and the plot kept me engaged the whole time."
    if col2.button("😡 Negative Sample"):
        sample_text = "Ideally, I would give this zero stars. The script was terrible and the characters were annoying."
    if col3.button("🤔 Tricky Sample"):
        sample_text = "The visuals were stunning, but the story didn't make any sense. I'm torn."

    # Input Area (updates session state if button clicked)
    if 'review_input' not in st.session_state:
        st.session_state.review_input = ""
    
    if sample_text:
        st.session_state.review_input = sample_text

    review_text = st.text_area("Your Review:", value=st.session_state.review_input, height=150, placeholder="Type a review or click a sample button...")

    if st.button("Analyze Sentiment 🚀"):
        if not review_text.strip():
            st.warning("Please enter text.")
        else:
            label, confidence, cleaned = analyze_review(review_text)
            
            color = "green" if label == "Positive" else "red"
            emoji = "😊" if label == "Positive" else "😡"
            
            st.markdown(f"### Result: :{color}[{label} {emoji}]")
            st.progress(int(confidence), text=f"Confidence: {confidence:.2f}%")
            
            st.subheader("🔍 Why?")
            explained_html = explain_text(review_text, cleaned)
            st.markdown(f"<div>{explained_html}</div>", unsafe_allow_html=True)
            st.caption("*Green = Positive words, Red = Negative words*")
