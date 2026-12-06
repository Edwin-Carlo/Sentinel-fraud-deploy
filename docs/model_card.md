# Model Card: Sentinel Fraud Classifier

## Detalles del Modelo
- **Arquitectura:** XGBoost Classifier + Calibración Isotónica.
- **Versión:** 1.0.0
- **Entrenado por:** Edwin Carlo Santos.

## Uso Previsto
- Detección de fraude en transacciones de dinero móvil en tiempo real.

## Datos de Entrenamiento
- **Dataset:** PaySim (simulación de transacciones).
- **Tamaño:** 5.7 millones de filas (Step 1-400).
- **Features:** Saldos, tipo de transacción, hora, día, etc.

## Métricas
- **F1-Score:** 0.8867
- **Recall:** 0.7982 (detecta el 79.8% de los fraudes).
- **Precision:** 0.9973 (casi no hay falsas alarmas).

## Limitaciones
- No usar como única fuente de decisión; debe ser supervisado por humanos.
- El comportamiento del fraude cambia con el tiempo (Concept Drift).
