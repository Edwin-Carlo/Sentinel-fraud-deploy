# Diccionario de Features - API de Predicción de Fraude

Esta API recibe los datos de una transacción y devuelve la probabilidad de que sea fraudulenta.

## Endpoint: `POST /predict`

| Campo | Tipo | Descripción | Ejemplo |
| :--- | :--- | :--- | :--- |
| `step` | int | Unidad de tiempo (1 hora) | 1 |
| `type` | string | Tipo de transacción (`TRANSFER`, `CASH_OUT`, etc.) | "TRANSFER" |
| `amount` | float | Monto de la transacción | 181.0 |
| `oldbalanceOrg` | float | Saldo del origen antes de la transacción | 181.0 |
| `newbalanceOrig` | float | Saldo del origen después de la transacción | 0.0 |
| `oldbalanceDest` | float | Saldo del destino antes de la transacción | 0.0 |
| `newbalanceDest` | float | Saldo del destino después de la transacción | 0.0 |
| `nameDest` | string | ID del cliente destino | "C123456789" |
| `nameOrig` | string | ID del cliente origen | "C987654321" |

## Response Body
| Campo | Tipo | Descripción |
| :--- | :--- | :--- |
| `is_fraud` | int | 0 = Normal, 1 = Fraude |
| `fraud_probability` | float | Probabilidad de fraude (0 a 1) |
| `message` | string | Mensaje descriptivo |
