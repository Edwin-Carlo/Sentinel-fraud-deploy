# Imagen base de Python 3.12 (ligera)
FROM python:3.12-slim

# Establecer el directorio de trabajo dentro del contenedor
WORKDIR /app

# Copiar el archivo de dependencias
COPY requirements.txt .

# Instalar las dependencias (sin caché para reducir tamaño)
RUN pip install --no-cache-dir -r requirements.txt

# Copiar el resto del código
COPY app/ ./app/
COPY docs/ ./docs/

# Exponer el puerto 8000
EXPOSE 8000

# Comando para ejecutar la API
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]