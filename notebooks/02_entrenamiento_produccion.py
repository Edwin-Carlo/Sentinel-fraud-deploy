import pandas as pd
import numpy as np
import joblib
import mlflow
import mlflow.sklearn
import dagshub
from pathlib import Path
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import f1_score, precision_score, recall_score, average_precision_score, confusion_matrix
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.model_selection import train_test_split
from mlflow.models import infer_signature

# 1. Configurar MLflow (DagsHub)
dagshub.init(repo_owner="Edwin-Carlo", repo_name="Sentinel-fraud-deploy", mlflow=True)
mlflow.set_tracking_uri("https://dagshub.com/Edwin-Carlo/Sentinel-fraud-deploy.mlflow")

# 2. Cargar datos
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "PS_20174392719_1491204439457_log.csv"
df = pd.read_csv(DATA_PATH)

# 3. Corte temporal EXIGIDO por el Curso IV
train_df = df[df['step'] <= 400].copy()
prod_df = df[df['step'] >= 401].copy()
print(f"Train: {len(train_df):,} | Fraud rate: {train_df['isFraud'].mean():.4f}")
print(f"Prod:  {len(prod_df):,} | Fraud rate: {prod_df['isFraud'].mean():.4f}")

# 4. Feature Engineering (TUS FEATURES ORIGINALES del Curso III)
def feature_engineering(data):
    data = data.copy()
    data['hour_of_day'] = data['step'] % 24
    data['day_of_week'] = (data['step'] // 24) % 7
    data['is_merchant_dest'] = data['nameDest'].str.startswith('M').astype(int)
    data['is_round_amount'] = (data['amount'] % 1000 == 0).astype(int)
    data['amount_log'] = np.log1p(data['amount'])
    data['dest_frequency'] = data.groupby('nameDest')['nameDest'].transform('count')
    data['orig_frequency'] = data.groupby('nameOrig')['nameOrig'].transform('count')
    data['is_night_transaction'] = ((data['hour_of_day'] < 6) | (data['hour_of_day'] > 22)).astype(int)
    data['dest_is_merchant_and_transfer'] = ((data['is_merchant_dest'] == 1) & (data['type'] == 'TRANSFER')).astype(int)
    data = pd.get_dummies(data, columns=['type'], prefix='type')
    cols_to_drop = ['nameOrig', 'nameDest', 'isFlaggedFraud']
    return data.drop(columns=[c for c in cols_to_drop if c in data.columns])

train_fe = feature_engineering(train_df)
prod_fe = feature_engineering(prod_df)

# 5. Separar X e y
X_train = train_fe.drop(columns=['isFraud'])
y_train = train_fe['isFraud']
X_prod = prod_fe.drop(columns=['isFraud'])
y_prod = prod_fe['isFraud']
X_prod = X_prod.reindex(columns=X_train.columns, fill_value=0)

# 6. Entrenar Gradient Boosting (TU MOTOR ORIGINAL)
print("Entrenando Gradient Boosting (esto puede tardar)...")
sample_weights = compute_sample_weight('balanced', y_train)
model = GradientBoostingClassifier(
    n_estimators=300, learning_rate=0.1588, max_depth=4,
    subsample=0.9261, min_samples_split=9, random_state=42
)
model.fit(X_train, y_train, sample_weight=sample_weights)
print("✅ Modelo entrenado")

# 7. Calibrar (misma lógica del Curso III)
print("Calibrando probabilidades (Isotonic)...")
X_cal, _, y_cal, _ = train_test_split(
    X_train, y_train, train_size=100000, stratify=y_train, random_state=42
)
modelo_robusto = CalibratedClassifierCV(estimator=model, method="isotonic", cv="prefit")
modelo_robusto.fit(X_cal, y_cal)
print("✅ Modelo calibrado")

# 8. Evaluar en Producción y buscar umbral óptimo (misma lógica del Curso III)
print("Evaluando en Producción...")
y_prod_proba = modelo_robusto.predict_proba(X_prod)[:, 1]
COSTO_FP, COSTO_FN = 10, 500
mejor_costo, mejor_umbral = float('inf'), 0.5
for u in np.arange(0.1, 0.99, 0.01):
    y_pred = (y_prod_proba >= u).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_prod, y_pred).ravel()
    costo = (fp * COSTO_FP) + (fn * COSTO_FN)
    if costo < mejor_costo:
        mejor_costo, mejor_umbral = costo, u

y_pred_final = (y_prod_proba >= mejor_umbral).astype(int)
metrics = {
    "f1_score": f1_score(y_prod, y_pred_final),
    "precision": precision_score(y_prod, y_pred_final, zero_division=0),
    "recall": recall_score(y_prod, y_pred_final, zero_division=0),
    "pr_auc": average_precision_score(y_prod, y_prod_proba),
    "costo_total": mejor_costo, "umbral_optimo": mejor_umbral
}
print("\n--- Métricas en Producción ---")
for k, v in metrics.items(): print(f"{k}: {v:.4f}")

# 9. Registrar en MLflow y guardar .pkl (con ruta corregida)
with mlflow.start_run(run_name="modelo_gb_step400_original"):
    mlflow.log_param("train_steps", "1-400")
    mlflow.log_param("prod_steps", "401-744")
    mlflow.log_param("model_type", "GradientBoosting_Calibrado")
    mlflow.log_metrics(metrics)
    firma = infer_signature(X_prod, y_prod_proba)
    mlflow.sklearn.log_model(modelo_robusto, "sentinel_model", signature=firma, input_example=X_prod.head(3))
    
    app_dir = Path(__file__).resolve().parent.parent / "app"
    app_dir.mkdir(parents=True, exist_ok=True)
    model_path = app_dir / "model.pkl"
    joblib.dump(modelo_robusto, model_path)
    mlflow.log_artifact(str(model_path))

print(f"\n✅ Modelo guardado en {model_path} y registrado en MLflow.")