import pandas as pd
import streamlit as st
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from xgboost import XGBClassifier
import numpy as np

st.set_page_config(page_title="Análisis de Costos", layout="wide")
st.title("📊 Clasificación Inteligente de Centros de Costo")

DATASET = "dataset_contabilidad_costos.csv"

@st.cache_data
def cargar_datos():
    return pd.read_csv(DATASET)

# Cargar datos
df = cargar_datos()
st.subheader("📁 Vista previa del dataset")
st.dataframe(df.head())

st.markdown("*Tamaño del dataset:* {} filas, {} columnas".format(df.shape[0], df.shape[1]))

# Validación de columnas
features = [
    'Unidades_Producidas',
    'Costo_Materia_Prima',
    'Costo_Mano_Obra',
    'Costo_Indirecto',
    'Horas_Maquina'
]
columnas_necesarias = features + ['Centro_Costo']
faltantes = [col for col in columnas_necesarias if col not in df.columns]
if faltantes:
    st.error(f"❌ Faltan columnas: {faltantes}")
    st.stop()

# ----------------------------------------
# 🔍 Limpieza de Datos
# ----------------------------------------
st.subheader("🧹 Limpieza de Datos")

# Eliminar duplicados
duplicados = df.duplicated().sum()
if duplicados > 0:
    df = df.drop_duplicates()
    st.warning(f"Se eliminaron {duplicados} registros duplicados.")
else:
    st.success("No se encontraron registros duplicados.")

# Eliminar filas con valores nulos en las columnas clave
df = df.dropna(subset=columnas_necesarias)
st.info("Filas con valores nulos en columnas clave han sido eliminadas.")

# Reemplazar posibles valores negativos no válidos con NaN
for col in features:
    df[col] = df[col].apply(lambda x: np.nan if x < 0 else x)

# Eliminar filas con valores nulos después del reemplazo de negativos
df = df.dropna(subset=features)
st.info("Se eliminaron registros con valores negativos no válidos.")

# Mostrar dimensiones finales
st.markdown(f"*Tamaño limpio del dataset:* {df.shape[0]} filas")

# ----------------------------------------
# ⚙ Ingeniería de Características
# ----------------------------------------

df['Costo_Total_Calculado'] = df['Costo_Materia_Prima'] + df['Costo_Mano_Obra'] + df['Costo_Indirecto']
df['Costo_Indirecto_Porcentaje'] = df['Costo_Indirecto'] / df['Costo_Total_Calculado']
df['Costo_Por_Hora'] = df['Costo_Total_Calculado'] / (df['Horas_Maquina'] + 1)

# Mostrar cálculo del costo total
st.subheader("💰 Comparación del Costo Total Calculado")
st.write("La siguiente variable se ha derivado automáticamente:")
st.dataframe(df[['Costo_Materia_Prima', 'Costo_Mano_Obra', 'Costo_Indirecto', 'Costo_Total_Calculado']].head())

# Distribución de clases
st.subheader("📌 Distribución de Centros de Costo")
st.bar_chart(df['Centro_Costo'].value_counts())

# Preparación del modelo
df_clean = df.copy()
label_encoder = LabelEncoder()
df_clean['Centro_Costo_Cod'] = label_encoder.fit_transform(df_clean['Centro_Costo'])

features_finales = features + ['Costo_Indirecto_Porcentaje', 'Costo_Por_Hora']
X = df_clean[features_finales]
y = df_clean['Centro_Costo_Cod']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Modelo Random Forest
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)
acc_rf = rf_model.score(X_test, y_test)
f1_rf = f1_score(y_test, y_pred_rf, average='weighted')

# Modelo XGBoost
xgb_model = XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='mlogloss')
xgb_model.fit(X_train, y_train)
y_pred_xgb = xgb_model.predict(X_test)
acc_xgb = xgb_model.score(X_test, y_test)
f1_xgb = f1_score(y_test, y_pred_xgb, average='weighted')

# Resultados
st.header("🔍 Comparación de Modelos")
st.write(f"🎲 *Random Forest* - Precisión: {acc_rf:.2%} | F1 Score: {f1_rf:.2f}")
st.write(f"🚀 *XGBoost*       - Precisión: {acc_xgb:.2%} | F1 Score: {f1_xgb:.2f}")

# Matriz de confusión
st.subheader("📉 Matriz de Confusión - XGBoost")
cm = confusion_matrix(y_test, y_pred_xgb)
fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=label_encoder.classes_,
            yticklabels=label_encoder.classes_,
            ax=ax)
plt.xlabel("Predicción")
plt.ylabel("Real")
st.pyplot(fig)

# Reporte
st.text("📋 Reporte de Clasificación (XGBoost)")
st.text(classification_report(y_test, y_pred_xgb, target_names=label_encoder.classes_))

# Formulario de predicción
st.header("📝 Predicción personalizada de Centro de Costo (XGBoost)")

with st.form("form_pred"):
    unidades = st.number_input("Unidades Producidas", min_value=1.0, max_value=10000.0, step=1.0)
    mp = st.number_input("Costo Materia Prima", min_value=0.0, max_value=50000.0, step=0.5)
    mo = st.number_input("Costo Mano de Obra", min_value=0.0, max_value=50000.0, step=1.0)
    ci = st.number_input("Costo Indirecto", min_value=0.0, max_value=10000.0, step=0.5)
    hm = st.number_input("Horas Máquina", min_value=0.0, max_value=5000.0, step=1.0)
    submit = st.form_submit_button("Predecir")

    if submit:
        costo_total_calc = mp + mo + ci
        costo_ind_pct = ci / costo_total_calc if costo_total_calc > 0 else 0
        costo_por_hora = costo_total_calc / (hm + 1)
        entrada = pd.DataFrame([[unidades, mp, mo, ci, hm, costo_ind_pct, costo_por_hora]],
                               columns=features_finales)
        pred_centro_cod = xgb_model.predict(entrada)[0]
        pred_centro = label_encoder.inverse_transform([pred_centro_cod])[0]
        costo_unitario = round(costo_total_calc / unidades, 2)

        st.success(f"🏷 Centro de Costo estimado: {pred_centro}")
        st.info(f"💵 Costo Total Calculado: Bs {round(costo_total_calc, 2)}")
        st.info(f"🔢 Costo Unitario Calculado: Bs {costo_unitario}")

# Reflexión
st.markdown("---")
st.markdown("### 🎓 Reflexión")
st.write(
    "Este proyecto demuestra cómo la IA puede apoyar decisiones operativas y contables al predecir de forma automatizada el centro de costo más probable. "
    "La limpieza de datos, la ingeniería de características y la correcta selección de modelos como XGBoost son claves para mejorar la precisión."
)
