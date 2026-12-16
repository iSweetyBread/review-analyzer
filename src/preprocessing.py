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

_TRAINING_DATA_PATH = 'data/training_dataset_reviews.csv'
_ACCEPTED_COLUMNS = ['reviewId', 'content', 'score']
_STOP_WORDS = set(stopwords.words('english')) - {'no', 'not', 'nor'}
_STEMMER = PorterStemmer()

# helper function for cleaning up review text: changes text to lowercase, removes stopwords and transforms words to their stems
def _clean_text(string: str) -> str:
    string = re.sub(r'[^a-zA-Z0-9 ]', '', string.lower().strip())
    tokens = [i for i in word_tokenize(string) if i not in _STOP_WORDS]
    return ' '.join(_STEMMER.stem(i) for i in tokens)

# helper function to label sentiment based on score
def _label_sentiment(score: int) -> str:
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
    df = df.dropna(subset=_ACCEPTED_COLUMNS).copy()
    df['content'] = df['content'].apply(_clean_text)
    df = df[df['content'] != '']
    df['rating-based_sentiment'] = df['score'].apply(_label_sentiment)
    
    return df

# splits training dataset into 80% training and 20% testing portions based on the given label
def split_dataset(df: pd.DataFrame, label: str) -> tuple:
    X_train_text, X_test_text, y_train, y_test = train_test_split(df['content'], df[label], test_size=0.2, random_state=42, stratify=df[label])
    vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)
    
    return (X_train, X_test, y_train, y_test, vectorizer)