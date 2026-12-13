FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

# CPU-only PyTorch keeps the image small (no CUDA libraries needed for serving)
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY app/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# app code + the model being served (model.pt and metrics.json come from the Kaggle run)
COPY app/main.py app/model.pt app/metrics.json ./

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
