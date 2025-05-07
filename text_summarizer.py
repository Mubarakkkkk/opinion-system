from transformers import pipeline, AutoModelForSeq2SeqLM, AutoTokenizer
import torch

# Cache for models to avoid reloading
summarization_models = {}

def get_summarization_model(model_name):
    """
    Load or retrieve a summarization model from cache.
    
    Args:
        model_name (str): The name of the model to use
        
    Returns:
        pipeline: The summarization pipeline
    """
    if model_name not in summarization_models:
        try:
            summarization_models[model_name] = pipeline(
                "summarization", 
                model=model_name,
                tokenizer=model_name
            )
        except Exception as e:
            raise Exception(f"Failed to load summarization model {model_name}: {str(e)}")
    
    return summarization_models[model_name]

def generate_summary(text, model_name="facebook/bart-large-cnn", max_length=150, min_length=40):
    """
    Generate a summary of the input text.
    
    Args:
        text (str): The text to summarize
        model_name (str): The name of the pre-trained model to use
        max_length (int): The maximum length of the summary in words
        min_length (int): The minimum length of the summary in words
        
    Returns:
        str: The generated summary
    """
    # For long documents, we need to chunk the text
    # Most models have a limit of around 1024 tokens
    max_input_length = 1024
    
    # Get the summarization model
    summarizer = get_summarization_model(model_name)
    
    # Estimate token count (rough approximation)
    estimated_token_count = len(text.split())
    
    if estimated_token_count <= max_input_length:
        # If text is within limits, summarize directly
        summary = summarizer(
            text, 
            max_length=max_length, 
            min_length=min_length, 
            do_sample=False
        )[0]['summary_text']
        
        return summary
    else:
        # For longer texts, we need to chunk and then combine summaries
        # Split text into sentences
        from text_processor import split_into_sentences
        sentences = split_into_sentences(text)
        
        # Create chunks of sentences that stay within token limits
        chunks = []
        current_chunk = []
        current_size = 0
        
        for sentence in sentences:
            sentence_size = len(sentence.split())
            if current_size + sentence_size > max_input_length:
                if current_chunk:  # Add current chunk if not empty
                    chunks.append(' '.join(current_chunk))
                current_chunk = [sentence]
                current_size = sentence_size
            else:
                current_chunk.append(sentence)
                current_size += sentence_size
        
        # Add the last chunk if it's not empty
        if current_chunk:
            chunks.append(' '.join(current_chunk))
        
        # Summarize each chunk
        chunk_summaries = []
        for chunk in chunks:
            chunk_summary = summarizer(
                chunk, 
                max_length=max(min_length, max_length // len(chunks)), 
                min_length=min(min_length, len(chunk.split()) // 4), 
                do_sample=False
            )[0]['summary_text']
            
            chunk_summaries.append(chunk_summary)
        
        # If we have multiple chunk summaries, summarize them again to get a cohesive summary
        if len(chunk_summaries) > 1:
            combined_summaries = ' '.join(chunk_summaries)
            final_summary = summarizer(
                combined_summaries, 
                max_length=max_length, 
                min_length=min_length, 
                do_sample=False
            )[0]['summary_text']
            
            return final_summary
        else:
            # If only one chunk, return its summary
            return chunk_summaries[0]
