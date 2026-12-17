FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/data/hf \
    SENTENCE_TRANSFORMERS_HOME=/data/hf \
    TOKENIZERS_PARALLELISM=false

# libgomp1 нужен torch, ca-certificates
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .

RUN pip install --upgrade pip \
 && pip install --index-url https://download.pytorch.org/whl/cpu torch \
 && pip install -r requirements.txt

COPY . .

ENTRYPOINT ["python"]
CMD ["indexator.py"]
