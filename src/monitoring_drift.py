import pandas as pd
import numpy as np
from pathlib import Path
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, ClassificationPreset
from evidently import ColumnMapping
import joblib

# 1. Cargar los datos
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "PS_20174392719_1491204439457_log.csv"
print("Cargando datos...")
columnas = ['step', 'type', 'amount', 'oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest', 'isFraud']
df = pd.read_csv(DATA_PATH, usecols=columnas)

# 2. Separar referencia (entrenamiento) y producción (futuro)
train_df = df[df['step'] <= 400].copy()
prod_df = df[df['step'] >= 401].copy()

# 3. Cargar el modelo
MODEL_PATH = Path(__file__).resolve().parent.parent / "app" / "model.pkl"
model = joblib.load(MODEL_PATH)

# 4. Función de feature engineering
def prep_features(data):
    data = data.copy()
    data['hour_of_day'] = data['step'] % 24
    data['day_of_week'] = (data['step'] // 24) % 7
    data['is_merchant_dest'] = 0  # Simplificado para este reporte
    data['is_round_amount'] = (data['amount'] % 1000 == 0).astype(int)
    data['amount_log'] = np.log1p(data['amount'])
    data['is_night_transaction'] = ((data['hour_of_day'] < 6) | (data['hour_of_day'] > 22)).astype(int)
    data['dest_is_merchant_and_transfer'] = 0
    data = pd.get_dummies(data, columns=['type'], prefix='type')
    return data.drop(columns=['isFraud'])

# --- PREPARAR DATOS DE ENTRENAMIENTO ---
X_train = prep_features(train_df)
X_train = X_train.reindex(columns=model.feature_names_in_, fill_value=0)
train_df['prediction'] = model.predict(X_train)
train_df['prediction_proba'] = model.predict_proba(X_train)[:, 1]

# --- PREPARAR DATOS DE PRODUCCIÓN ---
X_prod = prep_features(prod_df)
X_prod = X_prod.reindex(columns=model.feature_names_in_, fill_value=0)
prod_df['prediction'] = model.predict(X_prod)
prod_df['prediction_proba'] = model.predict_proba(X_prod)[:, 1]

# 5. Configurar Evidently para Drift y Clasificación
print("Generando reporte robusto (Data Drift + Classification)...")
column_mapping = ColumnMapping(
    target='isFraud',
    prediction='prediction',
    numerical_features=['step', 'amount', 'oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest']
)

report = Report(metrics=[
    DataDriftPreset(),
    ClassificationPreset()
])

# 6. Ejecutar el reporte (ahora ambos tienen la columna prediction)
report.run(reference_data=train_df, current_data=prod_df, column_mapping=column_mapping)

# 7. Guardar el reporte
output_path = Path(__file__).resolve().parent.parent / "reports"
output_path.mkdir(parents=True, exist_ok=True)
report.save_html(str(output_path / "data_drift_report.html"))

print(f"✅ Reporte robusto guardado en: {output_path / 'data_drift_report.html'}")