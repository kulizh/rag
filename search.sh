#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
usage: ./search.sh [-p KEY] [-q TEXT] [options]

  -p, --project KEY   проект
  -q, --query TEXT    запрос
  -k N                сколько фрагментов вернуть
  -u N                не больше N фрагментов с одной страницы
  -c N                длина текста фрагмента
  --min-score F       порог отсечения мусора, 0..1
  --json              вывод в JSON

Примеры:
  ./search.sh -p example -q 'Условия доставки?'
  ./search.sh --project example 'Условия доставки?' -k 10 -u 1
  ./search.sh -p example
EOF
}

cd "$(dirname "$0")"

case "${1:-}" in
  -h|--help)
    usage
    exit 0
    ;;
esac

if [[ -t 0 ]]; then
  docker compose run --rm app search_cli.py "$@"
else
  docker compose run --rm -T app search_cli.py "$@"
fi
