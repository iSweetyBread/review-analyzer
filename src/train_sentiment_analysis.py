from sklearn.neural_network import MLPClassifier
from src.preprocessing import (clean_text)
from src.evaluation import (evaluate)

import joblib
import os
import time

def train_sentiment_analysis_model(X_train, X_test, y_train, y_test, vectorizer, neurons, activation, solver):
    params = dict(
        hidden_layer_sizes=neurons,
        activation=activation,
        solver=solver,
        alpha=0.0001,
        random_state=42,
        verbose=True,
    )
    if solver == 'lbfgs':
        params.update(max_iter=1000)
    else:
        params.update(
            batch_size=128,
            learning_rate_init=0.01 if solver == 'sgd' else 0.001,
            max_iter=1000,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=5,
        )
    mlp = MLPClassifier(**params)
    
    start = time.perf_counter()
    mlp.fit(X_train, y_train)
    train_time = time.perf_counter() - start

    record = evaluate(mlp, X_train, X_test, y_train, y_test, neurons, activation, solver, train_time)

    os.makedirs('models', exist_ok=True)
    joblib.dump(mlp, f"models/sentiment_mlp__{'-'.join(map(str, neurons))}_{activation}_{solver}.joblib")
    joblib.dump(vectorizer, "models/tfidf_vectorizer.joblib")

    return mlp, record
    
def predict_sentiment(reviews, mlp, vectorizer):
    X = vectorizer.transform([clean_text(i) for i in reviews])
    return mlp.predict(X)