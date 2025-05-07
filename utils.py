import pandas as pd
import numpy as np

def format_sentiment_results(sentiment_results):
    """
    Format sentiment analysis results for display.
    
    Args:
        sentiment_results (dict): The sentiment analysis results
        
    Returns:
        tuple: (DataFrame with sentiment scores, overall sentiment label)
    """
    # Create a DataFrame for display
    sentiment_df = pd.DataFrame({
        'Sentiment': ['Positive', 'Neutral', 'Negative'],
        'Score': [
            sentiment_results['positive'],
            sentiment_results['neutral'],
            sentiment_results['negative']
        ]
    })
    
    # Sort by score in descending order
    sentiment_df = sentiment_df.sort_values('Score', ascending=False).reset_index(drop=True)
    
    # Determine the overall sentiment
    max_sentiment = sentiment_df.iloc[0]['Sentiment']
    
    return sentiment_df, max_sentiment

def check_text_length(text, min_words=20):
    """
    Check if the text is long enough for meaningful analysis.
    
    Args:
        text (str): The input text
        min_words (int): Minimum word count for valid analysis
        
    Returns:
        bool: True if text is long enough, False otherwise
    """
    word_count = len(text.split())
    return word_count >= min_words
