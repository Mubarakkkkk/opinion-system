import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
import spacy

# Download necessary NLTK data
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('punkt')
    nltk.download('stopwords')

# Load spaCy model
try:
    nlp = spacy.load('en_core_web_sm')
except OSError:
    import sys
    import subprocess
    subprocess.check_call([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])
    nlp = spacy.load('en_core_web_sm')

def preprocess_text(text):
    """
    Preprocess text for NLP tasks.
    
    Args:
        text (str): The input text to be preprocessed
        
    Returns:
        str: Preprocessed text
    """
    # Convert to lowercase
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    
    # Remove HTML tags
    text = re.sub(r'<.*?>', '', text)
    
    # Remove special characters and digits (but keep basic punctuation for sentence structure)
    text = re.sub(r'[^\w\s\.\,\!\?\-\']', '', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def split_into_sentences(text):
    """
    Split text into sentences.
    
    Args:
        text (str): The input text
        
    Returns:
        list: List of sentences
    """
    return sent_tokenize(text)

def extract_keywords(text, num_keywords=10):
    """
    Extract key terms from the text using spaCy.
    
    Args:
        text (str): The input text
        num_keywords (int): Number of keywords to extract
        
    Returns:
        list: List of keywords
    """
    doc = nlp(text)
    
    # Get all meaningful words (nouns, adjectives, verbs, adverbs)
    keywords = [token.lemma_ for token in doc 
                if (token.pos_ in ['NOUN', 'ADJ', 'VERB', 'ADV']) 
                and (not token.is_stop)]
    
    # Count frequency
    from collections import Counter
    keyword_freq = Counter(keywords)
    
    # Return most common keywords
    return keyword_freq.most_common(num_keywords)
