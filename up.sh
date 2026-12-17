#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
usage: ./up.sh [--mcp] [--index|--reindex] [--skip-model] [--verify] [--no-build]

  --mcp           поднять ещё и MCP-сервер по HTTP (127.0.0.1:8010/mcp)
  --index         после старта проиндексировать все проекты
  --reindex       то же с --force (пересчитать всё)
  --skip-model    не проверять и не качать веса
  --verify        полная проверка весов по sha256 из model.lock
  --no-build      не собирать образы (использовать готовые)
  -h, --help      эта справка

Без аргументов: создаёт .env, собирает образы, качает недостающие веса,
поднимает qdrant и api и проверяет /healthz.
EOF
}

cd "$(dirname "$0")"

INDEX=0
FORCE=0
SKIP_MODEL=0
VERIFY=0
BUILD=1
MCP=0

while (($#)); do
  case "$1" in
    --mcp) MCP=1; shift ;;
    --index) INDEX=1; shift ;;
    --reindex) INDEX=1; FORCE=1; shift ;;
    --skip-model) SKIP_MODEL=1; shift ;;
    --verify) VERIFY=1; shift ;;
    --no-build) BUILD=0; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "неизвестный аргумент: $1" >&2; usage >&2; exit 2 ;;
  esac
done

command -v docker >/dev/null || { echo "нет docker в PATH" >&2; exit 1; }
docker compose version >/dev/null || { echo "нет docker compose" >&2; exit 1; }

if [[ ! -f .env ]]; then
  cp .env.example .env
  echo "создан .env из .env.example"
fi

MODEL_DIR="$(grep -E '^MODEL_NAME=' .env 2>/dev/null | tail -n 1 | cut -d= -f2- || true)"
MODEL_DIR="${MODEL_DIR:-data/model/bge-m3}"

mkdir -p "$MODEL_DIR" data/state data/qdrant data/hf

if ((BUILD)); then
  echo "== образы: docker compose build app api mcp"
  docker compose build app api mcp
fi

if ((!SKIP_MODEL)); then
  missing=0
  for file in \
    pytorch_model.bin config.json modules.json \
    sentence_bert_config.json config_sentence_transformers.json \
    tokenizer.json tokenizer_config.json special_tokens_map.json \
    sentencepiece.bpe.model 1_Pooling/config.json; do
    [[ -f "$MODEL_DIR/$file" ]] || missing=1
  done

  if ((missing)); then
    echo "== весов нет, качаю по model.lock (~2.1 ГБ)"
    docker compose run --rm --no-deps -T app tools/parallel_download.py
    VERIFY=1
  fi

  if ((VERIFY)); then
    echo "== проверка весов"
    docker compose run --rm --no-deps -T app tools/verify_model.py
  fi
fi

echo "== qdrant + api"
SERVICES="qdrant api"
if ((MCP)); then
  SERVICES="$SERVICES mcp"
fi
docker compose up -d --wait $SERVICES

if ((INDEX)); then
  if ((FORCE)); then
    echo "== индексация всех проектов с --force"
    docker compose run --rm -T app indexator.py --force
  else
    echo "== индексация всех проектов"
    docker compose run --rm -T app indexator.py
  fi
fi

health="$(curl -fsS http://127.0.0.1:8000/healthz)"
echo "== /healthz: $health"

points="$(printf '%s' "$health" | sed -n 's/.*"points":\([0-9]*\).*/\1/p')"
project="$(ls projects/*.yaml 2>/dev/null | head -n 1 | xargs -I{} basename {} .yaml || true)"

echo
if [[ -z "$points" || "$points" == "0" ]]; then
  echo "индекс пуст — запустите: ./up.sh --index"
else
  echo "готово, точек в индексе: $points"
fi
if ((MCP)); then
  echo "MCP: http://127.0.0.1:8010/mcp"
fi
if [[ -n "$project" ]]; then
  echo "поиск: ./search.sh -p $project -q 'вопрос'"
fi
