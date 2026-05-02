import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
import joblib
import json

def train_and_save_models():
    print("Cargando el dataset...")
    # Cargar dataset
    data_path = "hepatitis+c+virus+hcv+for+egyptian+patients/HCV-Egy-Data.csv"
    if not os.path.exists(data_path):
        print(f"Error: No se encontro el archivo en {data_path}")
        return

    df = pd.read_csv(data_path)
    
    # El objetivo (target) es el estadio histológico (Baselinehistological staging)
    target_col = "Baselinehistological staging"
    
    # Remover también la clasificación (Grading) para evitar fuga de información (data leakage)
    cols_to_drop = [target_col, "Baseline histological Grading"]
    
    X = df.drop(columns=cols_to_drop)
    y = df[target_col]
    
    # Guardar los nombres de las características para la UI de Streamlit
    feature_names = list(X.columns)
    
    print("Dividiendo los datos...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Escalando características...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("Entrenando Regresión Logística...")
    log_reg = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
    log_reg.fit(X_train_scaled, y_train)
    acc_lr = log_reg.score(X_test_scaled, y_test)
    print(f"Accuracy LR: {acc_lr:.4f}")
    
    print("Entrenando Red Neuronal (MLPClassifier)...")
    nn_model = MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=1000, random_state=42)
    nn_model.fit(X_train_scaled, y_train)
    acc_nn = nn_model.score(X_test_scaled, y_test)
    print(f"Accuracy NN: {acc_nn:.4f}")
    
    print("Guardando modelos...")
    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler, "models/scaler.pkl")
    joblib.dump(log_reg, "models/log_reg.pkl")
    joblib.dump(nn_model, "models/nn_model.pkl")
    
    with open("models/feature_names.json", "w") as f:
        json.dump(feature_names, f)
        
    print("¡Modelos entrenados y guardados exitosamente!")

if __name__ == "__main__":
    train_and_save_models()
