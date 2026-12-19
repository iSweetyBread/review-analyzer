from src.preprocessing import (setup, load_training_data, preprocess_training_data, split_dataset)
from src.train_sentiment_analysis import (train_sentiment_analysis_model)
from src.evaluation import (plot_summary)

_TRAINING_DATA_PATH = 'data/training_dataset_reviews.csv'

setup()

training_data = load_training_data(filepath=_TRAINING_DATA_PATH)
preprocessed_data = preprocess_training_data(training_data)
X_train, X_test, y_train, y_test, vectorizer = split_dataset(preprocessed_data, 'rating-based_sentiment')

neuron_configs = [(64,), (128,), (256,), (128, 64,), (256, 128,), (256, 128, 64,)]
solvers = ['lbfgs', 'sgd', 'adam']
activation_funcs = ['relu', 'identity', 'logistic', 'tanh']

results = []
for neurons in neuron_configs:
    for solver in solvers:
        for function in activation_funcs:
            mlp, record = train_sentiment_analysis_model(X_train, X_test, y_train, y_test, vectorizer, neurons=neurons, activation=function, solver=solver)
            results.append(record)

plot_summary(results)