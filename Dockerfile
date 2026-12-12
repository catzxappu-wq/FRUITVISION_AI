# FRUITVISION AI - Portable Multi-Platform Container Image
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FRUITVISION_HOST=0.0.0.0 \
    PORT=5000

WORKDIR /app

# OpenCV & Pillow runtime system libraries on Debian Linux
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY . .

RUN python setup_folders.py

EXPOSE 5000

CMD ["python", "run_app.py", "--host", "0.0.0.0", "--port", "5000"]
