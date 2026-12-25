FROM python:3.12-slim

WORKDIR /app
RUN useradd -m -u 1000 user
COPY hf_space_inference/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY hf_space_inference /app/hf_space_inference
COPY ml /app/ml
COPY models /app/models
RUN chown -R user:user /app
USER user

EXPOSE 7860
CMD ["uvicorn", "hf_space_inference.app:app", "--host", "0.0.0.0", "--port", "7860"]
