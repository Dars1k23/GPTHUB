FROM python:3.14-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 HF_HOME=/data/huggingface
COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.16.0+cpu \
    && pip install --no-cache-dir -r requirements.txt
COPY gpthub/ gpthub/
CMD ["python", "-m", "uvicorn", "gpthub.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
