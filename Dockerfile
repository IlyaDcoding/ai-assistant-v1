FROM python:3.11-slim

# Исправляем уязвимости базового образа
RUN apt-get update && apt-get upgrade -y && \
    apt-get install -y ffmpeg && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Оптимизация кеша: сначала ставим библиотеки
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Копируем остальное (включая папку docs и faiss_index)
COPY . .

CMD ["python", "assistant.py"]