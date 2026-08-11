import os
import pickle
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler

def train_ids_model():
    print("🚀 Starting Random Forest model training workflow...")
    
    # 1. LOAD DATASET
    train_path = 'KDDTrain+.txt'
    if not os.path.exists(train_path):
        raise FileNotFoundError(f"❌ Error: {train_path} not found in the root directory.")
        
    # NSL-KDD has 43 columns (41 features, 1 class label, 1 difficulty score)
    df = pd.read_csv(train_path, header=None)
    
    # Drop the last difficulty score column if it exists (column index 42)
    if df.shape[1] == 43:
        df = df.drop(columns=[42])
        
    # Split into features (X) and target label (y)
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]
    
    # 2. PREPROCESSING: ENCODE CATEGORICAL COLUMNS
    # Columns 1, 2, and 3 in NSL-KDD are categorical text data (protocol, service, flag)
    categorical_cols = [1, 2, 3]
    encoders = {}
    
    print("📦 Preprocessing data and encoding categorical features...")
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        encoders[col] = le  # Save encoders to process future web app inputs
        
    # 3. SCALE FEATURES
    print("⚖️ Scaling numerical features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 4. TRAIN RANDOM FOREST MODEL
    print("🌲 Training Random Forest Classifier (this may take a moment)...")
    # Using 100 trees and balancing class weights for intrusion detection
    model = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
    model.fit(X_scaled, y)
    
    # 5. SAVE ARTIFACTS TO PICKLE FILES
    print("💾 Saving trained models and scalers...")
    
    with open('ids_model.pkl', 'wb') as f:
        pickle.dump(model, f)
        
    with open('scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
        
    # Also save the categorical encoders so your web app can translate user inputs
    with open('encoders.pkl', 'wb') as f:
        pickle.dump(encoders, f)
        
    print("✅ Success! 'ids_model.pkl', 'scaler.pkl', and 'encoders.pkl' generated.")

if __name__ == "__main__":
    train_ids_model()
