import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Ensure NLTK data is downloaded (lazy load)
def download_nltk_data():
    try:
        nltk.data.find('corpora/stopwords')
        nltk.data.find('corpora/wordnet')
    except LookupError:
        nltk.download('stopwords')
        nltk.download('wordnet')

class TextPreprocessor:
    def __init__(self):
        download_nltk_data()
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()

    def clean_text(self, text):
        if not isinstance(text, str):
            return ""
            
        # 1. Lowercase
        text = text.lower()
        
        # 2. Remove HTML tags (e.g. <br />)
        text = re.sub(r'<.*?>', '', text)
        
        # 3. Remove Special Characters & Numbers (Keep only alphabets)
        text = re.sub(r'[^a-z\s]', '', text)
        
        # 4. Tokenize
        tokens = text.split()
        
        # 5. Remove Stopwords & Lemmatize
        tokens = [self.lemmatizer.lemmatize(word) for word in tokens if word not in self.stop_words]
        
        return " ".join(tokens)
