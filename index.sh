#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
usage: ./index.sh [--dry-run] [--sitemap=<URL>] [arguments for indexator.py]

  --dry-run          показать страницы сайтмепа, которые будут проиндексированы
  --sitemap=<URL>    проект по этому сайтмепу: создать (Y/n) или переиндексировать
  -h, --help         эта справка

Без аргументов индексирует все включённые проекты.
Остальные аргументы уходят в indexator.py: --project KEY, --force, --limit N.
EOF
}

cd "$(dirname "$0")"

DRY_RUN=0
SITEMAP=""
PASS=()

while (($#)); do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --sitemap)
      SITEMAP="${2:?--sitemap требует URL}"
      shift 2
      ;;
    --sitemap=*)
      SITEMAP="${1#*=}"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      PASS+=("$1")
      shift
      ;;
  esac
done

if [[ -n $SITEMAP && $SITEMAP != http://* && $SITEMAP != https://* ]]; then
  echo "--sitemap: ожидался http(s) URL, получено '$SITEMAP'" >&2
  exit 2
fi

url_host() {
  local url="$1"
  url="${url#*://}"
  url="${url%%/*}"
  url="${url##*@}"
  url="${url%%:*}"
  printf '%s' "${url#www.}"
}

default_key() {
  local key="${1%%.*}"
  printf '%s' "$key" | tr '[:upper:]' '[:lower:]' | tr -c 'a-z0-9_-' '-' | sed 's/-*$//'
}

ask_key() {
  local answer
  read -r -p "Ключ проекта [$1]: " answer
  printf '%s' "${answer:-$1}"
}

confirm_yes() {
  local answer
  read -r -p "$1 [Y/n] " answer
  [[ -z $answer || $answer == [YyДд]* ]]
}

confirm_no() {
  local answer
  read -r -p "$1 [y/N] " answer
  [[ $answer == [YyДд]* ]]
}

find_project() {
  local url="$1" host="$2" short file sm name
  short="$(default_key "$host")"
  for file in projects/*.yaml projects/*.yml; do
    [[ -f $file ]] || continue
    name="$(basename "$file" | sed 's/\.[^.]*$//')"
    sm="$(sed -n 's/^sitemap:[[:space:]]*//p' "$file" | head -n 1)"
    sm="${sm%\"}"
    sm="${sm#\"}"
    sm="${sm%\'}"
    sm="${sm#\'}"
    if [[ $sm == "$url" ]]; then
      printf '%s' "$name"
      return 0
    fi
    if [[ $sm == http* && "$(url_host "$sm")" == "$host" ]]; then
      printf '%s' "$name"
      return 0
    fi
    if [[ $name == "$short" ]]; then
      printf '%s' "$name"
      return 0
    fi
  done
  return 1
}

create_project() {
  mkdir -p projects
  {
    printf 'name: %s\n' "$3"
    printf 'sitemap: %s\n' "$2"
    printf 'enabled: true\n'
  } >"projects/$1.yaml"
}

project_sitemap() {
  local file="projects/$1.yaml" sm
  [[ -f $file ]] || file="projects/$1.yml"
  [[ -f $file ]] || return 0
  sm="$(sed -n 's/^sitemap:[[:space:]]*//p' "$file" | head -n 1)"
  sm="${sm%\"}"
  sm="${sm#\"}"
  sm="${sm%\'}"
  sm="${sm#\'}"
  printf '%s' "$sm"
}

warn_sitemap() {
  local configured
  configured="$(project_sitemap "$1")"
  if [[ -n $configured && $configured != "$2" ]]; then
    echo "проект $1 настроен на $configured — индексация пойдёт по нему" >&2
  fi
}

run_indexator() {
  if ((${#PASS[@]})); then
    docker compose run --rm -T app indexator.py "$@" "${PASS[@]}"
  else
    docker compose run --rm -T app indexator.py "$@"
  fi
}

if [[ -z $SITEMAP ]]; then
  if ((DRY_RUN)); then
    run_indexator --dry-run
  else
    run_indexator
  fi
  exit $?
fi

host="$(url_host "$SITEMAP")"

if ((DRY_RUN)); then
  run_indexator --dry-run --sitemap "$SITEMAP"
  exit $?
fi

if key="$(find_project "$SITEMAP" "$host")"; then
  warn_sitemap "$key" "$SITEMAP"
  if ! confirm_no "Проект $key уже есть. Переиндексировать?"; then
    echo "отменено"
    exit 1
  fi
  run_indexator --project "$key"
  exit $?
fi

key="$(ask_key "$(default_key "$host")")"
if [[ ! $key =~ ^[a-z0-9][a-z0-9_-]{0,63}$ ]]; then
  echo "недопустимый ключ: '$key'" >&2
  exit 2
fi

if [[ -f "projects/$key.yaml" ]]; then
  warn_sitemap "$key" "$SITEMAP"
  if ! confirm_no "Проект $key уже есть. Переиндексировать?"; then
    echo "отменено"
    exit 1
  fi
  run_indexator --project "$key"
  exit $?
fi

if ! confirm_yes "Создать проект $key для $SITEMAP?"; then
  echo "отменено"
  exit 1
fi

create_project "$key" "$SITEMAP" "$host"
echo "создан projects/$key.yaml"
run_indexator --project "$key"
