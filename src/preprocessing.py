import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
import nltk
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
nltk.download("stopwords")
nltk.download("punkt")
nltk.download("punkt_tab")

_ACCEPTED_COLUMNS = ['reviewId', 'content', 'score']

# helper function that removes stop words from a string based on a passed list 
def _remove_stop_words(string: str):
    tokens = word_tokenize(string)
    stop_words = set(stopwords.words('english'))
    filtered_tokens = [i for i in tokens if i not in stop_words]
    return ' '.join(filtered_tokens)

# helper function for stemming strings of words
def _stem(string: str):
    ps = PorterStemmer()
    return ' '.join([ps.stem(i) for i in word_tokenize(string)])

# helper function to label sentiment based on score
def _label_sentiment(score):
    if score <= 2: return 'negative'
    elif score == 3: return 'neutral'
    else: return 'positive'

# loads training .csv file and returns dataframe with only relevant columns
def load_training_data(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    df = df.drop([i for i in list(df.columns) if i not in _ACCEPTED_COLUMNS], axis=1).drop_duplicates()
    return df

# transforms each review to lower case, removes stop words, reduces words to their stems
# and gives a sentiment label for each entry
def preprocess_training_data(df: pd.DataFrame) -> pd.DataFrame:
    df['content'] = df['content'].apply(lambda x: re.sub(r'[^a-zA-Z0-9 ]', '', x.lower().strip()))
    df['content'] = df['content'].apply(lambda x: _remove_stop_words(x))
    df['content'] = df['content'].apply(lambda x: _stem(x))
    df = df[df['content'] != '']
    
    df['rating-based_sentiment'] = df['score'].apply(_label_sentiment)
    
    return df

# converts text into numerical form by term frequency-inverse document frequency
def tfidf(df: pd.DataFrame):
    vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), stop_words='english')
    return vectorizer.fit_transform(df['content'])

# splits training dataset into 80% training and 20% testing portions based on the given label
def split_datasset(df: pd.DataFrame, label: str):
    X_train, X_test, Y_train, Y_test = train_test_split(tfidf(df), df[label], test_size=0.2, random_state=42, stratify=df[label])
    return (X_train, X_test, Y_train, Y_test)