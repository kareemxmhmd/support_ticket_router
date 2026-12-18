FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Install CPU-only PyTorch and minimal serving dependencies (no pandas/sklearn/matplotlib)
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install --no-cache-dir transformers "fastapi[standard]" pyyaml

COPY configs/ ./configs/
COPY src/ ./src/
COPY serving/ ./serving/
COPY artifacts/ ./artifacts/

EXPOSE 8000

CMD ["uvicorn", "serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
