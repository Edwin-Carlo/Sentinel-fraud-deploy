# 🛡️ Sentinel Fraud Deploy
## Sistema de detección de fraude transaccional mediante Machine Learning y MLOps

<p align="center">

**End-to-End Machine Learning Engineering | Fraud Detection | MLOps**

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Container-Docker-2496ED.svg)](https://www.docker.com/)
[![MLflow](https://img.shields.io/badge/Experiment_Tracking-MLflow-0194E2.svg)](https://mlflow.org/)
[![License](https://img.shields.io/badge/Status-Academic_Project-orange.svg)]()

</p>

**Sentinel Fraud Deploy** es un proyecto de Machine Learning Engineering orientado al desarrollo, entrenamiento, evaluación, despliegue y monitoreo de un modelo predictivo para la detección de transacciones potencialmente fraudulentas en operaciones de dinero móvil.

El proyecto implementa un flujo integral de MLOps (*Machine Learning Operations*), desde el procesamiento de datos y entrenamiento del modelo hasta su exposición mediante una API REST, contenerización con Docker, despliegue en la nube y monitoreo de métricas y cambios en la distribución de los datos.

---

## 📌 Información general

| Elemento | Descripción |
|---|---|
| Proyecto | Sentinel Fraud Deploy |
| Dominio | Financial Fraud Detection |
| Tipo de ML | Aprendizaje supervisado |
| Problema | Clasificación binaria |
| Dataset | PaySim Synthetic Mobile Money Transactions |
| Modelo final | XGBoost Classifier + Calibración Isotónica |
| API | FastAPI |
| Tracking | MLflow + DagsHub |
| Contenerización | Docker |
| CI/CD | GitHub Actions |
| Monitoreo | Prometheus + Grafana + Evidently AI |
| Cloud Deployment | Render |
| Versión | 1.0.0 |
| Autor | Edwin Carlo Santos |
| Fecha | Diciembre 2026 |

### 🔗 Enlaces del proyecto

- **Repositorio GitHub:** https://github.com/Edwin-Carlo/Sentinel-fraud-deploy
- **Experimentos MLflow / DagsHub:** https://dagshub.com/Edwin-Carlo/Sentinel-fraud-deploy.mlflow
- **API desplegada:** https://sentinel-fraud-api-latest.onrender.com
- **Documentación Swagger:** https://sentinel-fraud-api-latest.onrender.com/docs

---

# 📚 Tabla de contenidos

1. [Descripción del proyecto](#1-descripción-del-proyecto)
2. [Problema de negocio y objetivos](#2-problema-de-negocio-y-objetivos)
3. [Dataset y análisis de datos](#3-dataset-y-análisis-de-datos)
4. [Arquitectura del proyecto](#4-arquitectura-del-proyecto)
5. [Ingeniería de características](#5-ingeniería-de-características)
6. [Entrenamiento y selección del modelo](#6-entrenamiento-y-selección-del-modelo)
7. [Evaluación y resultados](#7-evaluación-y-resultados)
8. [Arquitectura MLOps](#8-arquitectura-mlops)
9. [API REST con FastAPI](#9-api-rest-con-fastapi)
10. [Contenerización con Docker](#10-contenerización-con-docker)
11. [Integración y despliegue continuo (CI/CD)](#11-integración-y-despliegue-continuo-cicd)
12. [Monitoreo y observabilidad](#12-monitoreo-y-observabilidad)
13. [Estructura del repositorio](#13-estructura-del-repositorio)
14. [Instalación y ejecución local](#14-instalación-y-ejecución-local)
15. [Uso de la API](#15-uso-de-la-api)
16. [Seguimiento de experimentos](#16-seguimiento-de-experimentos)
17. [Reproducibilidad y estrategia Git](#17-reproducibilidad-y-estrategia-git)
18. [Documentación complementaria](#18-documentación-complementaria)
19. [Limitaciones y consideraciones](#19-limitaciones-y-consideraciones)
20. [Conclusiones](#20-conclusiones)

---

# 1. Descripción del proyecto

Sentinel Fraud Deploy implementa un sistema de detección de fraude financiero mediante técnicas de Machine Learning, con capacidad de generar predicciones a través de una API REST.

La solución busca transformar un modelo analítico desarrollado en Python en un servicio de predicción accesible, escalable y monitoreable.

A diferencia de un proyecto tradicional de Data Science, cuyo resultado suele limitarse al entrenamiento y evaluación de un modelo, Sentinel incorpora componentes de ingeniería necesarios para llevar el modelo a un entorno de ejecución.

El flujo contempla:

- Preparación y transformación de datos.
- Ingeniería de características.
- Entrenamiento y evaluación de modelos predictivos.
- Optimización del umbral de clasificación.
- Registro de experimentos mediante MLflow.
- Versionamiento y gestión de artefactos.
- Desarrollo de una API REST mediante FastAPI.
- Empaquetado del servicio con Docker.
- Automatización del proceso CI/CD.
- Despliegue en infraestructura cloud.
- Monitoreo de métricas operativas y cambios en los datos.

El resultado es una arquitectura integral que conecta las etapas de desarrollo analítico con la operación de un servicio de Machine Learning.

# 2. Problema de negocio y objetivos

## 2.1. Definición del problema

Las transacciones financieras digitales pueden presentar patrones asociados a actividades fraudulentas, especialmente en operaciones de transferencia y retiro de dinero.

La identificación de estas operaciones mediante reglas estáticas puede resultar insuficiente cuando los patrones de comportamiento cambian o cuando existen relaciones no lineales entre las características de las transacciones.

Por esta razón, se plantea el desarrollo de un modelo de clasificación supervisada que estime la probabilidad de fraude para cada transacción.

## 2.2. Objetivo general

Desarrollar e implementar un sistema de detección de fraude transaccional basado en Machine Learning, integrado en una arquitectura MLOps que permita generar predicciones mediante una API REST y realizar seguimiento de su comportamiento en producción.

## 2.3. Objetivos específicos

1. Analizar y preparar el conjunto de datos PaySim.
2. Construir características relevantes para identificar patrones transaccionales.
3. Entrenar y comparar diferentes algoritmos de clasificación.
4. Optimizar el desempeño del modelo considerando el desbalance de clases.
5. Evaluar el modelo mediante métricas apropiadas para detección de fraude.
6. Implementar un servicio de inferencia mediante FastAPI.
7. Registrar experimentos y artefactos con MLflow y DagsHub.
8. Contenerizar la aplicación mediante Docker.
9. Automatizar procesos de integración y despliegue mediante GitHub Actions.
10. Incorporar mecanismos de monitoreo mediante Prometheus, Grafana y Evidently AI.

## 2.4. Formulación del problema de Machine Learning

| Característica | Definición |
|---|---|
| Paradigma | Supervised Learning |
| Algoritmo | Clasificación binaria |
| Variable objetivo | `isFraud` |
| Clase 0 | Transacción legítima |
| Clase 1 | Transacción fraudulenta |
| Unidad de análisis | Transacción financiera |
| Métrica principal | F1-score |
| Métricas complementarias | Precision, Recall, ROC-AUC y PR-AUC |
| Estrategia de evaluación | División temporal |

La variable objetivo del modelo se define de la siguiente manera:

| Valor de \(Y_i\) | Significado |
| :---: | :--- |
| **1** | Transacción fraudulenta |
| **0** | Transacción legítima |

# 3. Dataset y análisis de datos

## 3.1. Fuente de información

Se utiliza el conjunto de datos **PaySim Synthetic Mobile Money Transactions**, disponible en Kaggle.

PaySim es un simulador de transacciones de dinero móvil que genera datos sintéticos a partir de patrones de comportamiento de un sistema financiero.

El dataset permite desarrollar y evaluar modelos de detección de fraude en operaciones digitales.

**Fuente:** [PaySim – Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1)

## 3.2. Características generales

| Característica | Valor |
|---|---:|
| Total de transacciones | 6.362.620 |
| Variables originales | 11 |
| Transacciones fraudulentas | 8.213 |
| Tasa de fraude | 0,1291 % |
| Tipo de información | Transacciones sintéticas |
| Variable objetivo | `isFraud` |

## 3.3. Descripción de variables

| Variable | Tipo | Descripción |
|---|---|---|
| `step` | Integer | Unidad temporal. Cada paso representa una hora. |
| `type` | String | Tipo de transacción. |
| `amount` | Float | Importe de la transacción. |
| `nameOrig` | String | Identificador del cliente de origen. |
| `oldbalanceOrg` | Float | Saldo del origen antes de la transacción. |
| `newbalanceOrig` | Float | Saldo del origen después de la transacción. |
| `nameDest` | String | Identificador del cliente de destino. |
| `oldbalanceDest` | Float | Saldo del destino antes de la transacción. |
| `newbalanceDest` | Float | Saldo del destino después de la transacción. |
| `isFraud` | Integer | Indicador de fraude. |
| `isFlaggedFraud` | Integer | Indicador de alerta de fraude del dataset original. |

## 3.4. División temporal de los datos

Para evitar una evaluación basada en una partición aleatoria que pueda introducir información del futuro en el entrenamiento, se implementa una división temporal.

| Conjunto | Condición | Propósito |
|---|---|---|
| Entrenamiento | `step <= 400` | Ajuste del modelo |
| Producción / evaluación | `step >= 401` | Evaluación temporal fuera de muestra |

Esta estrategia permite simular un escenario en el cual el modelo se entrena con información histórica y posteriormente recibe transacciones correspondientes a periodos posteriores.

La separación temporal es especialmente relevante para problemas financieros, donde los patrones transaccionales pueden evolucionar a través del tiempo.

---

# 4. Arquitectura del proyecto

Sentinel utiliza una arquitectura modular que integra los componentes de Data Science, Machine Learning Engineering y MLOps.

## 4.1. Arquitectura general

```mermaid
flowchart TD
    A["Dataset PaySim"] --> B["Preparación de datos"]
    B --> C["Feature Engineering"]
    C --> D["División temporal"]
    D --> E["Entrenamiento y optimización"]
    E --> F["Evaluación del modelo"]
    F --> G["MLflow + DagsHub"]
    F --> H["Artefacto del modelo"]
    H --> I["FastAPI"]
    I --> J["Docker"]
    J --> K["DockerHub"]
    K --> L["Render Cloud"]
    L --> M["API REST"]
    M --> N["Prometheus"]
    N --> O["Grafana"]
    M --> P["Evidently AI"]
```

## 4.2. Componentes de la arquitectura

| Capa | Tecnología | Función |
|---|---|---|
| Datos | PaySim / Pandas | Preparación y procesamiento |
| Modelado | Scikit-learn / XGBoost | Entrenamiento y evaluación |
| Experimentación | MLflow | Registro de experimentos |
| Gestión de experimentos | DagsHub | Centralización de resultados |
| Servicio de inferencia | FastAPI | Exposición del modelo |
| Servidor ASGI | Uvicorn | Ejecución de la API |
| Contenerización | Docker | Empaquetado de la aplicación |
| Registro de imágenes | DockerHub | Almacenamiento de imágenes |
| Automatización | GitHub Actions | Pipeline CI/CD |
| Despliegue | Render | Ejecución cloud |
| Observabilidad | Prometheus | Recolección de métricas |
| Visualización | Grafana | Dashboards |
| Data Drift | Evidently AI | Evaluación de cambios en los datos |

---

# 5. Ingeniería de características

La ingeniería de características permite transformar las variables originales del dataset en información que facilite la identificación de patrones de fraude.

Entre las características consideradas se encuentran:

- Información monetaria de la transacción.
- Saldos antes y después de la operación.
- Tipo de transacción.
- Información temporal.
- Indicadores derivados de los saldos.
- Identificación del tipo de destino.

## 5.1. Características derivadas

Entre las variables utilizadas en el desarrollo se encuentra:

`amount_to_balance_ratio`

Esta característica representa una relación entre el importe de la transacción y el saldo disponible del origen.

También se considera:

`is_merchant_dest`

Indicador derivado del identificador del destino, que permite distinguir determinados tipos de destinatarios.

La transformación de las variables originales se realiza antes de alimentar el modelo.

## 5.2. Prevención de Data Leakage

Una de las decisiones importantes del proyecto fue evitar la utilización de características que no estarían disponibles al momento de realizar una predicción real.

En particular, se eliminaron las variables:

- `dest_frequency`
- `orig_frequency`

Estas características podían introducir información que no estaría disponible al momento de evaluar una transacción individual en tiempo real.

La eliminación de estas variables redujo el rendimiento observado inicialmente, pasando de un F1-score cercano a 0,99 a un resultado más realista de aproximadamente 0,88.

Esta decisión prioriza la viabilidad operativa del modelo frente a resultados artificialmente elevados derivados de información no disponible en producción.

---

# 6. Entrenamiento y selección del modelo

## 6.1. Modelos evaluados

Se compararon diferentes algoritmos de clasificación para identificar una alternativa adecuada para la detección de fraude.

Los modelos considerados fueron:

- Logistic Regression.
- Random Forest Classifier.
- XGBoost Classifier.

## 6.2. Desbalance de clases

El dataset presenta una proporción muy reducida de transacciones fraudulentas respecto al total de operaciones.

La tasa de fraude es aproximadamente 0,1291 %, por lo que existe un importante desbalance entre las clases.

Este aspecto requiere una estrategia de evaluación que no dependa exclusivamente de la exactitud (*Accuracy*).

Por ello, se consideran especialmente:

- Precision.
- Recall.
- F1-score.
- PR-AUC.

## 6.3. Modelo final

El modelo seleccionado para el despliegue es **XGBoost Classifier con calibración isotónica**, mediante `CalibratedClassifierCV`.

La calibración busca mejorar la correspondencia entre las probabilidades estimadas por el modelo y la frecuencia observada de los resultados.

El modelo utiliza un umbral de clasificación de 0,10 para determinar cuándo una transacción debe clasificarse como potencialmente fraudulenta.

La decisión de utilizar un umbral inferior a 0,50 responde a la necesidad de adaptar la clasificación al contexto de detección de fraude, donde el costo de los falsos negativos puede ser relevante.

---

# 7. Evaluación y resultados

## 7.1. Comparación de modelos

Los resultados obtenidos durante el proceso de experimentación son los siguientes:

| Modelo | F1-score | Precision | Recall | PR-AUC | Costo financiero (Bs) |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0,45 | 0,50 | 0,41 | 0,40 | 417.120 |
| Random Forest | 0,72 | 0,95 | 0,58 | 0,68 | 214.540 |
| XGBoost (Producción) | 0,8867 | 0,9973 | 0,7982 | 0,8976 | 377.080 |

## 7.2. Resultados del modelo final

<details>
<summary><strong>Ver métricas del modelo XGBoost</strong></summary>

| Métrica | Resultado |
|---|---:|
| F1-score | 0,8867 |
| Precision | 0,9973 |
| Recall | 0,7982 |
| PR-AUC | 0,8976 |
| Umbral de clasificación | 0,10 |

</details>

### Interpretación

**Precision = 0,9973**

Indica que una proporción muy elevada de las transacciones identificadas como fraudulentas corresponde efectivamente a operaciones fraudulentas dentro del conjunto de evaluación.

**Recall = 0,7982**

El modelo identifica aproximadamente el 79,82 % de las transacciones fraudulentas existentes en el conjunto de evaluación.

**F1-score = 0,8867**

Representa el equilibrio entre Precision y Recall.

**PR-AUC = 0,8976**

Permite evaluar la capacidad de discriminación del modelo considerando la relación entre Precision y Recall, particularmente importante ante el desbalance de clases.

Los resultados corresponden al conjunto temporal de evaluación y no deben interpretarse como una garantía de rendimiento futuro.

---

# 8. Arquitectura MLOps

El proyecto incorpora un flujo MLOps para conectar el desarrollo del modelo con su despliegue y operación.

## 8.1. Experiment Tracking

Se utiliza MLflow para registrar los experimentos de entrenamiento.

Entre los elementos que pueden gestionarse se encuentran:

- Parámetros del modelo.
- Métricas de evaluación.
- Resultados de experimentación.
- Artefactos generados.
- Versiones de modelos.

DagsHub permite centralizar el seguimiento de los experimentos y facilitar su consulta.

**Repositorio de experimentos:**

https://dagshub.com/Edwin-Carlo/Sentinel-fraud-deploy.mlflow

## 8.2. Model Artifact

El modelo entrenado se serializa para su posterior utilización en el servicio de inferencia.

El artefacto se encuentra integrado en la aplicación y permite cargar el modelo sin necesidad de ejecutar nuevamente el proceso de entrenamiento en cada solicitud.

## 8.3. Inferencia

La inferencia se realiza mediante FastAPI.

El flujo de procesamiento es:

1. Recepción de la solicitud.
2. Validación de los datos de entrada.
3. Transformación de las características.
4. Carga y ejecución del modelo.
5. Obtención de la probabilidad estimada.
6. Aplicación del umbral de clasificación.
7. Devolución de la respuesta en formato JSON.

---

# 9. API REST con FastAPI

La aplicación utiliza FastAPI para exponer el modelo como un servicio de predicción.

FastAPI permite construir servicios web con validación de datos, documentación automática y una estructura adecuada para aplicaciones de Machine Learning.

## 9.1. Endpoint de predicción

| Método | Endpoint | Descripción |
|---|---|---|
| POST | `/predict` | Predicción de fraude |
| GET | `/metrics` | Métricas de aplicación |

La documentación interactiva se encuentra disponible mediante Swagger UI:

https://sentinel-fraud-api-latest.onrender.com/docs

## 9.2. Ejemplo de solicitud

```json
{
    "step": 1,
    "type": "TRANSFER",
    "amount": 181.0,
    "oldbalanceOrg": 181.0,
    "newbalanceOrig": 0.0,
    "oldbalanceDest": 0.0,
    "newbalanceDest": 0.0,
    "nameOrig": "C987654321",
    "nameDest": "C123456789"
}
```

## 9.3. Ejemplo conceptual de respuesta

```json
{
    "fraud_probability": 0.95,
    "prediction": 1,
    "classification": "Fraudulent"
}
```

*Nota: Los campos y valores de esta respuesta son ilustrativos. La estructura definitiva depende de la implementación de `app/main.py`.*

---

# 10. Contenerización con Docker

Docker permite empaquetar la API, sus dependencias y el entorno de ejecución en una imagen independiente.

Esto facilita mantener consistencia entre los entornos de desarrollo y despliegue.

## 10.1. Imagen Docker

La imagen del servicio se publica en DockerHub:

`edwincarlo/sentinel-fraud-api:latest`

## 10.2. Ventajas de la contenerización

- Portabilidad del servicio.
- Independencia del entorno local.
- Reproducibilidad del despliegue.
- Gestión de dependencias.
- Facilidad de integración con plataformas cloud.

## 10.3. Ejecución del contenedor

```bash
docker build -t sentinel-fraud-api .
```

```bash
docker run -p 8000:8000 sentinel-fraud-api
```

La API estará disponible en:

http://localhost:8000/docs

---

# 11. Integración y despliegue continuo (CI/CD)

El proyecto contempla GitHub Actions como herramienta de automatización del proceso de integración y despliegue.

El archivo de configuración se encuentra en:

`.github/workflows/ci-cd.yml`

El pipeline está diseñado para ejecutarse ante actualizaciones de la rama principal.

## 11.1. Flujo de automatización

```mermaid
flowchart TD
    A["Push a GitHub"] --> B["GitHub Actions"]
    B --> C["Instalación de dependencias"]
    C --> D["Validaciones y pruebas"]
    D --> E["Construcción de imagen Docker"]
    E --> F["Verificación de imagen"]
    F --> G["Publicación en DockerHub"]
    G --> H["Despliegue en Render"]
```

## 11.2. Beneficios

- Automatización de tareas repetitivas.
- Validación de cambios en el código.
- Mayor consistencia en la construcción de imágenes.
- Reducción de errores manuales.
- Facilita la entrega continua de nuevas versiones.

La ejecución efectiva de cada etapa depende de la configuración de credenciales, secretos y servicios externos del repositorio.

---

# 12. Monitoreo y observabilidad

El monitoreo es un componente fundamental del proyecto, ya que permite realizar seguimiento tanto al funcionamiento de la aplicación como al comportamiento de los datos.

Se incorporan dos dimensiones:

1. Monitoreo de la aplicación.
2. Monitoreo de la distribución de los datos.

## 12.1. Prometheus

Prometheus permite recolectar métricas expuestas por la API mediante el endpoint:

`/metrics`

Entre las métricas consideradas se encuentran:

- `predictions_total`
- `request_count_total`

Estas métricas permiten realizar seguimiento al volumen de solicitudes y predicciones generadas.

## 12.2. Grafana

Grafana permite visualizar las métricas recolectadas por Prometheus mediante dashboards.

La integración facilita el seguimiento del comportamiento operativo del servicio.

## 12.3. Evidently AI

Evidently AI se utiliza para evaluar posibles cambios en la distribución de los datos.

Se realiza una comparación entre los datos utilizados durante el entrenamiento y los datos correspondientes al conjunto de producción.

Durante el análisis se identificaron cambios de distribución en variables como:

- `amount`
- `oldbalanceOrg`

Estos cambios representan señales de Data Drift que deben ser analizadas para determinar si pueden afectar el rendimiento del modelo.

## 12.4. Diferencia entre Data Drift y Concept Drift

**Data Drift**

Se presenta cuando cambia la distribución de las características de entrada del modelo.

**Concept Drift**

Se produce cuando cambia la relación entre las variables de entrada y la variable objetivo.

La identificación de Data Drift no implica automáticamente que el modelo haya perdido capacidad predictiva. Es necesario complementar el análisis con métricas de rendimiento cuando se disponga de etiquetas reales.

---

# 13. Estructura del repositorio

La estructura general del proyecto es la siguiente:

```text
Sentinel-fraud-deploy/
│
├── .github/
│   └── workflows/
│       └── ci-cd.yml
│
├── app/
│   ├── __init__.py
│   ├── main.py
│   └── model.pkl
│
├── docs/
│   ├── diccionario_features.md
│   └── model_card.md
│
├── monitoring/
│   └── prometheus.yml
│
├── reports/
│   └── data_drift_report.html
│
├── src/
│   ├── __init__.py
│   └── monitoring_drift.py
│
├── notebooks/
│   └── 02_entrenamiento_produccion.py
│
├── .dockerignore
├── build-constraints.txt
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── README.md
└── .gitignore
```

### Descripción de directorios

| Directorio / Archivo | Responsabilidad |
|---|---|
| `.github/workflows/` | Automatización CI/CD |
| `app/` | Aplicación FastAPI y artefacto del modelo |
| `docs/` | Documentación técnica |
| `monitoring/` | Configuración de Prometheus |
| `reports/` | Reportes de monitoreo |
| `src/` | Código de monitoreo de datos |
| `notebooks/` | Desarrollo y entrenamiento |
| `Dockerfile` | Construcción de la imagen |
| `docker-compose.yml` | Orquestación local |
| `requirements.txt` | Dependencias |
| `README.md` | Documentación principal |

*La estructura representa la organización documental prevista del repositorio; debe mantenerse sincronizada con los archivos efectivamente versionados.*

---

# 14. Instalación y ejecución local

## 14.1. Requisitos previos

Para ejecutar el proyecto se requiere:

- Python 3.11 o superior.
- Git.
- Docker Desktop.
- Cuenta de GitHub.
- Acceso al repositorio.
- Acceso a DagsHub para consultar experimentos.

## 14.2. Clonar el repositorio

```bash
git clone https://github.com/Edwin-Carlo/Sentinel-fraud-deploy.git
```

Ingresar al directorio:

```bash
cd Sentinel-fraud-deploy
```

## 14.3. Crear entorno virtual

Utilizando `uv`:

```bash
uv venv
```

En Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

En Linux o macOS:

```bash
source .venv/bin/activate
```

## 14.4. Instalar dependencias

```bash
uv pip install -r requirements.txt
```

## 14.5. Ejecutar la API

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Acceder a la documentación:

http://localhost:8000/docs

## 14.6. Ejecutar servicios de monitoreo

Si se encuentra configurado el archivo `docker-compose.yml`:

```bash
docker compose up -d
```

Para detener los servicios:

```bash
docker compose down
```

---

# 15. Uso de la API

Una vez iniciada la aplicación, se puede realizar una solicitud de predicción.

## 15.1. Desde Swagger UI

Ingresar a:

http://localhost:8000/docs

Seleccionar el endpoint `POST /predict`.

Introducir los datos de la transacción y ejecutar la solicitud.

## 15.2. Desde Python

```python
import requests

url = "http://localhost:8000/predict"

transaction = {
    "step": 1,
    "type": "TRANSFER",
    "amount": 181.0,
    "oldbalanceOrg": 181.0,
    "newbalanceOrig": 0.0,
    "oldbalanceDest": 0.0,
    "newbalanceDest": 0.0,
    "nameOrig": "C987654321",
    "nameDest": "C123456789"
}

response = requests.post(url, json=transaction)

print(response.status_code)
print(response.json())
```

La respuesta permitirá consultar la clasificación y la probabilidad estimada por el modelo, conforme a la estructura implementada en la API.

---

# 16. Seguimiento de experimentos

Los experimentos del proyecto se centralizan mediante MLflow y DagsHub.

Esta integración permite conservar evidencia del proceso de entrenamiento y facilitar la comparación entre alternativas de modelado.

**Acceso:**

https://dagshub.com/Edwin-Carlo/Sentinel-fraud-deploy.mlflow

Los elementos relevantes del seguimiento experimental incluyen:

- Algoritmos evaluados.
- Parámetros de entrenamiento.
- Métricas de desempeño.
- Resultados de optimización.
- Artefactos del modelo.
- Identificación del modelo seleccionado.

El seguimiento de experimentos contribuye a la trazabilidad y reproducibilidad del desarrollo de Machine Learning.

---

# 17. Reproducibilidad y estrategia Git

El proyecto utiliza Git y GitHub para el control de versiones.

Se contempla una estrategia basada en ramas:

| Rama | Propósito |
|---|---|
| `main` | Versión estable del proyecto |
| `development` | Integración de desarrollos |

## 17.1. Convención de commits

Se utilizan convenciones de mensajes que permiten identificar el propósito de cada cambio.

| Prefijo | Uso |
|---|---|
| `feat:` | Nueva funcionalidad |
| `fix:` | Corrección de errores |
| `docs:` | Actualización documental |
| `chore:` | Mantenimiento y configuración |

Ejemplos:

```bash
git add .
git commit -m "feat: implement fraud prediction API"
```

```bash
git commit -m "fix: correct feature preprocessing"
```

```bash
git commit -m "docs: update project README"
```

---

# 18. Documentación complementaria

Además de este README, el proyecto contempla documentación técnica específica.

| Documento | Descripción |
|---|---|
| `docs/model_card.md` | Características, finalidad, métricas y limitaciones del modelo |
| `docs/diccionario_features.md` | Definición y descripción de las características |
| `reports/data_drift_report.html` | Evidencia del análisis de Data Drift |
| `.github/workflows/ci-cd.yml` | Configuración del pipeline de automatización |

Esta separación permite mantener el README como documento de referencia general y distribuir los detalles técnicos en archivos especializados.

---

# 19. Limitaciones y consideraciones

## 19.1. Naturaleza del dataset

PaySim utiliza información sintética, por lo que sus patrones no representan necesariamente la totalidad de los comportamientos fraudulentos de un sistema financiero real.

## 19.2. Desbalance de clases

La baja proporción de transacciones fraudulentas exige utilizar métricas adecuadas y revisar periódicamente los resultados del modelo.

## 19.3. Evolución de los patrones de fraude

Los patrones de fraude pueden cambiar con el tiempo, generando Data Drift o Concept Drift.

Por ello, es necesario implementar procesos periódicos de evaluación y eventual reentrenamiento.

## 19.4. Disponibilidad del servicio

El despliegue utiliza Render. En planes gratuitos, el servicio puede experimentar suspensión temporal por inactividad y presentar latencia inicial al recibir nuevas solicitudes.

## 19.5. Interpretación de las predicciones

Las predicciones deben utilizarse como mecanismos de identificación y priorización de operaciones potencialmente fraudulentas.

El resultado del modelo no constituye, por sí solo, una prueba definitiva de fraude.

## 19.6. Consideraciones de seguridad

Para un entorno financiero real se deben considerar, entre otros aspectos:

- Autenticación y autorización de solicitudes.
- Protección de información sensible.
- Cifrado de comunicaciones.
- Gestión segura de credenciales.
- Registro de eventos.
- Control de acceso a los servicios.
- Disponibilidad y continuidad operativa.

---

# 20. Conclusiones

Sentinel Fraud Deploy demuestra la implementación de un flujo integral de Machine Learning Engineering aplicado a la detección de fraude transaccional.

El proyecto integra las principales etapas necesarias para llevar un modelo desde el desarrollo analítico hasta su exposición como servicio:

1. Preparación y análisis de datos.
2. Ingeniería de características.
3. Entrenamiento y evaluación de algoritmos.
4. Optimización del modelo y del umbral de clasificación.
5. Seguimiento experimental mediante MLflow y DagsHub.
6. Desarrollo de una API REST mediante FastAPI.
7. Contenerización con Docker.
8. Automatización mediante GitHub Actions.
9. Despliegue en Render.
10. Monitoreo mediante Prometheus, Grafana y Evidently AI.

Uno de los principales aportes del proyecto es la integración de componentes de Data Science y MLOps en una solución funcional, priorizando no solamente el rendimiento predictivo, sino también la posibilidad de desplegar, mantener y monitorear el modelo.

De esta manera, Sentinel constituye una experiencia práctica de aplicación de Machine Learning Engineering en el dominio de los servicios financieros.

---

## 👨‍💻 Autor

**Edwin Carlo Santos**

Machine Learning Engineering | Data Science | Financial Risk Analytics

**Proyecto académico:** Especialización en Machine Learning Engineering – Curso IV.

**Repositorio:** [GitHub – Sentinel Fraud Deploy](https://github.com/Edwin-Carlo/Sentinel-fraud-deploy)

---

<p align="center">

**Sentinel Fraud Deploy — From Data Science to Production**

*Building reliable and observable Machine Learning systems.*

</p>