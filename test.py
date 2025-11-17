import streamlit as st
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import streamlit as st
import numpy as np
import pickle
from keras.models import load_model
from keras.preprocessing.sequence import pad_sequences
from keras.preprocessing.text import one_hot
import regex as re
from nltk.corpus import stopwords
from nltk.stem.snowball import SnowballStemmer
import nltk
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('wordnet')

# Load the trained model
model = load_model('fake_news_detector.h5')

# Load stopwords
stop_words = stopwords.words('english')

# Preprocessing functions
def preprocess_filter(text, stem=False):
    text_cleaning = "\b0\S*|\b[^A-Za-z0-9]+"
    text = re.sub(text_cleaning, " ", str(text.lower()).strip())
    tokens = []
    for token in text.split():
        if token not in stop_words:
            if stem:
                stemmer = SnowballStemmer(language='english')
                token = stemmer.stem(token)
            tokens.append(token)
    return " ".join(tokens)

def word_embedding(text, vocab_size=5000):
    preprocessed_text = preprocess_filter(text)
    return one_hot(preprocessed_text, vocab_size)

def prediction_input_processing(text, max_length=42):
    encoded = word_embedding(text)
    padded_encoded_title = pad_sequences([encoded], maxlen=max_length, padding='pre')
    output = model.predict(padded_encoded_title)
    return 'Real News' if output[0][0] > 0.4 else 'Fake News'

# Streamlit UI
st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")

# Custom CSS for styling
st.markdown("""
    <style>
        body {
            background-size: cover;
            background-repeat: no-repeat;
            background-attachment: fixed;
            background-position: center;
        }
        .title {
            font-size: 32px;
            color: red;
            text-align: center;
            font-weight: bold;
            text-shadow: 1px 2px 1px #000000;
        }
        .stTextInput, .stButton>button {
            width: 100%;
        }
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown('<p class="title">Enhancing Fake News Detection: A Hybrid Model Combining AI Techniques</p>', unsafe_allow_html=True)

# Input field for news text
user_news = st.text_area("Enter the news article to check:", height=150,placeholder="Please enter the news article to analyze")

# Predict button
if st.button("Check News Authenticity",type='primary'):
    if user_news.strip():
        news_type = prediction_input_processing(user_news)
        
        #check box to show the news
        if news_type == "Fake News":
            st.error(f"The news is classified as: {news_type}")
            with st.form(key='my_form'):
                #article length
                st.markdown("<h3 style='text-align: center; color: green;'>AI Content Analysis</h3>", unsafe_allow_html=True)
                col1,col2=st.columns(2)
                col1.markdown("Article Length: "+str(len(user_news)))
                #number of words
                col1.markdown("Number of Words: "+str(len(user_news.split())))
                #number of sentences
                col1.markdown("Number of Sentences: "+str(user_news.count('.')))
                #number of paragraphs
                col1.markdown("Number of Paragraphs: "+str(user_news.count('\n')))
                #average word length
                words = user_news.split()
                avg_word_length = np.mean([len(word) for word in words])
                col1.markdown("Average Word Length: "+str(avg_word_length))
                #average sentence length
                sentences = user_news.split('.')
                avg_sentence_length = np.mean([len(sentence.split()) for sentence in sentences])
                col1.markdown("Average Sentence Length: "+str(avg_sentence_length))
                #display the word cloud
                wordcloud = WordCloud(width = 800, height = 800, 
                    background_color ='white', 
                    stopwords = None, 
                    min_font_size = 10).generate(user_news)
                plt.figure(figsize = (8, 8), facecolor = None)
                plt.imshow(wordcloud)
                plt.axis("off")
                #caption
                plt.title("Word Cloud of the News Article")
                col2.pyplot(fig=plt)
                col1,col2,col3=st.columns([2,1,2])
                button = col2.form_submit_button("Go Back",type='primary')
                if button:
                    st.empty()
        else:
            st.markdown(
            """
            <style>
            /* Apply background image to the main content area */
            .main {
                background-image: url("https://i.ytimg.com/vi/nrh5f6ZnaqU/hq720.jpg?sqp=-oaymwE7CK4FEIIDSFryq4qpAy0IARUAAAAAGAElAADIQj0AgKJD8AEB-AH-CYAC0AWKAgwIABABGBMgMCh_MA8=&rs=AOn4CLAel45m4LxHTPVnGdkHFRfJTad6HA");
                background-size: cover;
                background-position: center;
                background-repeat: no-repeat;
                background-color: rgba(255, 255, 255, 0.8);
                background-blend-mode: overlay;
            }
            </style>
            """,
            unsafe_allow_html=True
            )
            st.success(f"The news is classified as: {news_type}")
            
    else:
        st.warning("Please enter a news article to analyze.")
