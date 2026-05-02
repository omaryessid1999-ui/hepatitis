import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Configuración de página
st.set_page_config(page_title="Predicción de Hepatitis C", layout="wide")

@st.cache_resource
def load_models():
    """Carga los modelos y el escalador una sola vez."""
    try:
        scaler = joblib.load("models/scaler.pkl")
        log_reg = joblib.load("models/log_reg.pkl")
        nn_model = joblib.load("models/nn_model.pkl")
        with open("models/feature_names.json", "r") as f:
            feature_names = json.load(f)
        return scaler, log_reg, nn_model, feature_names
    except Exception as e:
        st.error(f"Error cargando modelos. Asegúrate de ejecutar train_models.py primero. Detalles: {e}")
        return None, None, None, None

scaler, log_reg, nn_model, feature_names = load_models()

st.title("Predicción de Estadio de Fibrosis - Hepatitis C (HCV)")
st.write("Esta aplicación predice el estadio histológico usando modelos entrenados con pacientes egipcios.")

if feature_names is None:
    st.stop()

tab1, tab2 = st.tabs(["Predicción Individual", "Predicción por Lotes"])

with tab1:
    st.header("Predicción Individual")
    st.write("Ingresa los datos clínicos del paciente:")
    
    # Formulario para entrada individual
    with st.form("individual_form"):
        # Crear input para cada feature dinámicamente, agrupado en columnas para que no sea muy largo
        cols = st.columns(3)
        input_data = {}
        for i, feature in enumerate(feature_names):
            col_idx = i % 3
            with cols[col_idx]:
                # Asumimos que los valores por defecto pueden ser 0 para simplificar
                input_data[feature] = st.number_input(f"{feature}", value=0.0)
                
        submit_button = st.form_submit_button(label="Predecir")

    if submit_button:
        # Convertir a DataFrame
        input_df = pd.DataFrame([input_data])
        
        # Escalar
        input_scaled = scaler.transform(input_df)
        
        # Predecir
        pred_lr = log_reg.predict(input_scaled)[0]
        pred_nn = nn_model.predict(input_scaled)[0]
        
        st.subheader("Resultados de la Predicción")
        col_res1, col_res2 = st.columns(2)
        with col_res1:
            st.info(f"**Regresión Logística:** Estadio {pred_lr}")
        with col_res2:
            st.info(f"**Red Neuronal:** Estadio {pred_nn}")

with tab2:
    st.header("Predicción por Lotes")
    st.write("Sube un archivo CSV con los datos de múltiples pacientes.")
    
    uploaded_file = st.file_uploader("Sube tu archivo CSV", type=["csv"])
    
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        st.write("Vista previa de los datos cargados:")
        st.dataframe(batch_df.head())
        
        # Verificar que el batch_df tenga todas las features requeridas
        missing_features = [f for f in feature_names if f not in batch_df.columns]
        if missing_features:
            st.error(f"El archivo subido no contiene todas las columnas requeridas. Faltan: {missing_features}")
        else:
            X_batch = batch_df[feature_names]
            X_batch_scaled = scaler.transform(X_batch)
            
            # Realizar predicciones
            batch_df["Prediccion_LR"] = log_reg.predict(X_batch_scaled)
            batch_df["Prediccion_NN"] = nn_model.predict(X_batch_scaled)
            
            st.write("Resultados de predicción añadidos al dataset:")
            st.dataframe(batch_df[[f for f in feature_names[:3]] + ["Prediccion_LR", "Prediccion_NN"]])
            
            # Descargar resultados
            csv_result = batch_df.to_csv(index=False)
            st.download_button("Descargar Resultados (CSV)", data=csv_result, file_name="resultados_prediccion_hcv.csv", mime="text/csv")
            
            # Mostrar matriz de confusión si la variable objetivo original está presente
            target_col = "Baselinehistological staging"
            if target_col in batch_df.columns:
                st.subheader("Evaluación de Modelos (Matrices de Confusión)")
                
                y_true = batch_df[target_col]
                
                col_m1, col_m2 = st.columns(2)
                
                with col_m1:
                    st.write("**Regresión Logística**")
                    fig_lr, ax_lr = plt.subplots(figsize=(5,4))
                    ConfusionMatrixDisplay.from_predictions(y_true, batch_df["Prediccion_LR"], ax=ax_lr, cmap="Blues")
                    st.pyplot(fig_lr)
                    
                with col_m2:
                    st.write("**Red Neuronal**")
                    fig_nn, ax_nn = plt.subplots(figsize=(5,4))
                    ConfusionMatrixDisplay.from_predictions(y_true, batch_df["Prediccion_NN"], ax=ax_nn, cmap="Oranges")
                    st.pyplot(fig_nn)
