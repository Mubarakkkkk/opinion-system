from transformers import pipeline, AutoModelForSequenceClassification, AutoTokenizer
import torch
import numpy as np

# Cache for models to avoid reloading
sentiment_models = {}

def get_sentiment_model(model_name):
    """
    Load or retrieve a sentiment analysis model from cache.
    
    Args:
        model_name (str): The name of the model to use
        
    Returns:
        pipeline: The sentiment analysis pipeline
    """
    if model_name not in sentiment_models:
        try:
            sentiment_models[model_name] = pipeline(
                "sentiment-analysis", 
                model=model_name,
                tokenizer=model_name, 
                return_all_scores=True
            )
        except Exception as e:
            raise Exception(f"Failed to load sentiment model {model_name}: {str(e)}")
    
    return sentiment_models[model_name]

def analyze_sentiment(text, model_name="distilbert-base-uncased-finetuned-sst-2-english"):
    """
    Perform sentiment analysis on the input text.
    
    Args:
        text (str): The text to analyze
        model_name (str): The name of the pre-trained model to use
        
    Returns:
        dict: Sentiment analysis results including scores for positive, negative, and neutral
    """
    # For longer texts, split into chunks to avoid token length issues
    max_chunk_length = 512  # Most models have a limit around 512 tokens
    
    # Simple chunking by approximate length
    words = text.split()
    chunks = []
    chunk = []
    current_length = 0
    
    for word in words:
        if current_length + len(word.split()) > max_chunk_length:
            chunks.append(' '.join(chunk))
            chunk = [word]
            current_length = len(word.split())
        else:
            chunk.append(word)
            current_length += len(word.split())
    
    if chunk:
        chunks.append(' '.join(chunk))
    
    # If text is short enough, don't chunk
    if not chunks:
        chunks = [text]
    
    # Get sentiment model
    sentiment_pipeline = get_sentiment_model(model_name)
    
    # Process each chunk
    all_results = []
    for chunk in chunks:
        if not chunk.strip():  # Skip empty chunks
            continue
            
        chunk_result = sentiment_pipeline(chunk)[0]
        all_results.append(chunk_result)
    
    # Aggregate results from all chunks
    aggregated_results = {}
    
    # Initialize with all possible labels
    sentiment_labels = set()
    for result in all_results:
        for item in result:
            sentiment_labels.add(item['label'])
    
    for label in sentiment_labels:
        aggregated_results[label] = 0
    
    # Compute average score for each sentiment label
    for result in all_results:
        for item in result:
            aggregated_results[item['label']] += item['score'] / len(all_results)
    
    # Standardize output format
    standardized_output = {
        'positive': aggregated_results.get('POSITIVE', aggregated_results.get('positive', 0)),
        'neutral': aggregated_results.get('NEUTRAL', aggregated_results.get('neutral', 0)),
        'negative': aggregated_results.get('NEGATIVE', aggregated_results.get('negative', 0))
    }
    
    return standardized_output
