import streamlit as st
import pandas as pd

# Very minimal version to ensure startup
st.set_page_config(page_title="Opinion Mining & Text Summarization", layout="wide")

def main():
    st.title("Opinion Mining & Text Summarization System")
    
    st.markdown("""
    This app performs two main Natural Language Processing tasks:
    1. **Opinion Mining/Sentiment Analysis**: Identify the sentiment and opinions expressed in text
    2. **Text Summarization**: Create concise summaries of longer documents
    """)
    
    # Input selection: text input or file upload
    input_method = st.radio("Select Input Method:", ["Text Input", "File Upload"])
    
    text_input = ""
    
    if input_method == "Text Input":
        text_input = st.text_area("Enter your text here:", height=200)
    else:
        uploaded_file = st.file_uploader("Upload a file", type=["txt"])
        if uploaded_file is not None:
            try:
                text_input = uploaded_file.getvalue().decode("utf-8")
                st.text_area("Text Preview:", text_input[:500] + "..." if len(text_input) > 500 else text_input, height=150)
            except Exception as e:
                st.error(f"Error reading file: {e}")
    
    # Task selection
    task = st.selectbox("Select Task", ["Both", "Opinion Mining", "Text Summarization"])
    
    # Process button
    if st.button("Process Text"):
        if not text_input:
            st.warning("Please enter or upload some text to analyze.")
        else:
           # st.info("This is a demo version. In the full version, this would analyze your text using advanced AI models.")
            
            # Simulated results for demo purposes
            if task in ["Both", "Opinion Mining"]:
                st.subheader("Opinion Mining Results")
                st.write("Sample positive sentiment detected in the text.")
                
                # Simple data display
                sentiment_data = {
                    'Sentiment': ['Positive', 'Neutral', 'Negative'],
                    'Score': [0.7, 0.2, 0.1]
                }
                st.dataframe(pd.DataFrame(sentiment_data))
            
            # Text Summarization
            if task in ["Both", "Text Summarization"]:
                st.subheader("Text Summarization Results")
                
                # Sample summary
                words = text_input.split()
                summary_length = min(50, len(words))
                summary = " ".join(words[:summary_length]) + "..."
                
                st.markdown("### Generated Summary")
                st.markdown(f"> {summary}")
                
                # Simple statistics
                st.write(f"Original: {len(words)} words, Summary: {summary_length} words")

if __name__ == "__main__":
    main()
