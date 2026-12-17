#!/usr/bin/env bash
set -u

cd "$(dirname "$0")/.."

MODEL=$(grep -E '^MODEL_NAME=' .env | cut -d= -f2-)
IMAGE=ai-rag-app
NAME=ai-rag-fetch
STALL_SECONDS=${STALL_SECONDS:-120}
CHECK=20

ALLOW=${MODEL_ALLOW_PATTERNS:-"config.json,config_sentence_transformers.json,modules.json,sentence_bert_config.json,tokenizer.json,tokenizer_config.json,special_tokens_map.json,sentencepiece.bpe.model,pytorch_model.bin,1_Pooling/*"}

if [ -z "$MODEL" ]; then
  echo "MODEL_NAME not found in .env"
  exit 1
fi

download() {
  docker run --rm --name "$NAME" \
    -e HF_HOME=/data/hf \
    -e SENTENCE_TRANSFORMERS_HOME=/data/hf \
    -e MODEL_NAME="$MODEL" \
    -e MODEL_ALLOW_PATTERNS="$ALLOW" \
    -v "$PWD/data/hf:/data/hf" \
    -v "$PWD:/app" -w /app "$IMAGE" \
    tools/fetch_model.py
}

for attempt in $(seq 1 40); do
  echo "[$attempt] загрузка $MODEL"
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  download &
  runner=$!

  last=$(du -sk data/hf | cut -f1)
  stalled=0
  while kill -0 "$runner" 2>/dev/null; do
    sleep "$CHECK"
    now=$(du -sk data/hf | cut -f1)
    if [ "$now" -le "$last" ]; then
      stalled=$((stalled + CHECK))
      echo "   нет прогресса ${stalled}s, сейчас ${now} КБ"
      if [ "$stalled" -ge "$STALL_SECONDS" ]; then
        echo "   перезапускаю загрузку"
        docker kill "$NAME" >/dev/null 2>&1 || true
        break
      fi
    else
      stalled=0
      last=$now
      echo "   ${now} КБ"
    fi
  done

  if wait "$runner"; then
    echo "готово: $MODEL"
    exit 0
  fi
done

echo "не удалось скачать за 40 попыток"
exit 1
