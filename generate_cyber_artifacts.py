import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib

def generate_cyber_data(n_samples=5000):
    np.random.seed(42)
    
    # Generate features for network traffic
    # Features: packet_size_bytes, connection_duration_ms, failed_logins, error_rate, num_connections
    packet_size = np.random.normal(loc=500, scale=200, size=n_samples)
    duration = np.random.exponential(scale=100, size=n_samples)
    failed_logins = np.random.poisson(lam=0.5, size=n_samples)
    error_rate = np.random.uniform(0, 0.1, size=n_samples)
    connections = np.random.poisson(lam=5, size=n_samples)
    
    # Target: is_malware (0 or 1)
    # Let's create a logical relationship: malware tends to have more failed logins, higher error rates, and weird packet sizes
    logits = -2 + (failed_logins * 1.5) + (error_rate * 20) + ((packet_size > 800).astype(int) * 1.2) - (duration * 0.001)
    probabilities = 1 / (1 + np.exp(-logits))
    
    is_malware = (np.random.rand(n_samples) < probabilities).astype(int)
    
    # Introduce some noise to make it realistic (not perfectly separable)
    noise_indices = np.random.choice(n_samples, size=int(n_samples * 0.05), replace=False)
    is_malware[noise_indices] = 1 - is_malware[noise_indices]
    
    df = pd.DataFrame({
        'packet_size_bytes': np.abs(packet_size),
        'connection_duration_ms': np.abs(duration),
        'failed_logins': failed_logins,
        'error_rate': error_rate,
        'num_connections': connections,
        'is_malware': is_malware
    })
    
    return df

def main():
    print("Generating Cybersecurity Dataset...")
    df = generate_cyber_data(5000)
    
    # Save the dataset
    data_path = 'cyber_test_data.csv'
    df.to_csv(data_path, index=False)
    print(f"Saved dataset to {data_path} (Shape: {df.shape})")
    
    print("Training Random Forest Classifier...")
    X = df.drop('is_malware', axis=1)
    y = df['is_malware']
    
    # Split to simulate a training process, but we will save the whole thing or just the model
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    model.fit(X_train, y_train)
    
    score = model.score(X_test, y_test)
    print(f"Model trained. Test Accuracy: {score*100:.2f}%")
    
    model_path = 'cyber_rf_model.joblib'
    joblib.dump(model, model_path)
    print(f"Saved model to {model_path}")

if __name__ == "__main__":
    main()
