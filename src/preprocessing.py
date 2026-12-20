import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
import nltk
from nltk.stem import PorterStemmer
from nltk.corpus import stopwords
from emoji import demojize
from contractions import fix
import numpy as np
from scipy.sparse import hstack, csr_matrix

import matplotlib.pyplot as plt

_ACCEPTED_COLUMNS = ['content', 'score', 'hour_sin', 'hour_cos']
_STOP_WORDS = set(stopwords.words('english')) - {'no', 'not', 'nor', 'but', 'never'}
_STEMMER = PorterStemmer()

# helper function to download nltk data
def setup():
    nltk.download("stopwords")
    nltk.download("punkt")
    nltk.download("punkt_tab")

# helper function for cleaning up review text: changes text to lowercase, removes stopwords, transforms words to their stems, expands contractions and replaces emojis with text
def clean_text(string: str) -> str:
    string = re.sub(r'[^a-zA-Z0-9 ]', '', fix(demojize(string)).lower().strip())
    tokens = [i for i in string.split() if i not in _STOP_WORDS]
    return ' '.join(_STEMMER.stem(i) for i in tokens)

# helper function to label sentiment based on score
def _label_sentiment(score: int) -> str:
    if score <= 2: return 'negative'
    elif score == 3: return 'neutral'
    else: return 'positive'

# loads training .csv file and returns dataframe with only relevant columns
def load_training_data(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath)    
    df['at'] = pd.to_datetime(df['at'])
    df['hour'] = df['at'].dt.hour
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df = df.drop([i for i in list(df.columns) if i not in _ACCEPTED_COLUMNS], axis=1)
    return df

# transforms each review to lower case, removes stop words, reduces words to their stems
# and gives a sentiment label for each entry
def preprocess_training_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=_ACCEPTED_COLUMNS).copy()
    df['content'] = df['content'].apply(clean_text)
    df = df[df['content'] != '']
    df = df.drop_duplicates(subset=['content', 'score'])
    df['rating-based_sentiment'] = df['score'].apply(_label_sentiment)
    
    return df

# splits training dataset into 70% training and 30% testing portions based on the given label
def split_dataset(df: pd.DataFrame, label: str) -> tuple:
    X_train_df, X_test_df, y_train, y_test = train_test_split(df[['content', 'hour_sin', 'hour_cos']], df[label], test_size=0.3, random_state=42, stratify=df[label])
    vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
    X_train_text = vectorizer.fit_transform(X_train_df['content'])
    X_test_text = vectorizer.transform(X_test_df['content'])
    X_train = hstack([X_train_text, csr_matrix(X_train_df[['hour_sin', 'hour_cos']].values)]).tocsr()
    X_test = hstack([X_test_text, csr_matrix(X_test_df[['hour_sin', 'hour_cos']].values)]).tocsr()
    
    return (X_train, X_test, y_train, y_test, vectorizer)