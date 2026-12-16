import pandas as pd

# loads 
def load_training_data(filepath):
    df = pd.read_csv(filepath)
    df = df.drop([i for i in list(df.columns) if i not in ['reviewId', 'content', 'score']], axis=1).drop_duplicates().dropna(subset=['reviewId'])
    return df

aaa = load_training_data('data/training_dataset__reviews.csv')
print(aaa)
print(list(aaa.columns))