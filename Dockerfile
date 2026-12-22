FROM python:3.12-slim

WORKDIR /app

RUN useradd -m appuser
COPY backend/requirements-render.txt /app/requirements-render.txt
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
    torch torchvision \
    && pip install --no-cache-dir -r /app/requirements-render.txt

COPY backend /app/backend
COPY ml /app/ml
COPY models/master_model /app/models/master_model
COPY data /app/data

RUN chown -R appuser:appuser /app
USER appuser

ENV OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=2 DISABLE_GRADCAM=true
EXPOSE 8000
CMD ["sh", "-c", "uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
