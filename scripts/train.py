import pandas as pd
import numpy as np
import json
import os
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

def main():
    # Load dataset
    df = pd.read_csv('dataset/winequality-red.csv', sep=';')
    
    # If the dataset uses commas instead, handle it gracefully
    if len(df.columns) == 1:
        df = pd.read_csv('dataset/winequality-red.csv', sep=',')

    # Select specific features
    features = [
        'alcohol',
        'sulphates',
        'citric acid',
        'volatile acidity',
        'density'
    ]
    target = 'quality'
    
    X = df[features]
    y = df[target]

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train RandomForestRegressor
    model = RandomForestRegressor(n_estimators=100, max_depth=15, random_state=42)
    model.fit(X_train, y_train)

    # Compute metrics
    predictions = model.predict(X_test)
    mse = mean_squared_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    # Print metrics to console
    print(f"MSE: {mse}")
    print(f"R2 Score: {r2}")

    # Save outputs
    os.makedirs('outputs', exist_ok=True)
    
    # Save model artifact
    joblib.dump(model, 'outputs/model.pkl')
    
    # Save metrics
    metrics = {
        "mse": mse,
        "r2": r2
    }
    with open('outputs/metrics.json', 'w') as f:
        json.dump(metrics, f, indent=4)

if __name__ == "__main__":
    main()
