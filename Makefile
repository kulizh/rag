.PHONY: build up down start index index-one reindex search api mcp mcp-http sh logs venv test lint verify-model update-model

start:
	./up.sh

build:
	# сервисы в профилях (app, mcp) `docker compose build` по умолчанию пропускает
	docker compose build api app mcp

up:
	docker compose up -d qdrant api

down:
	docker compose down

index:
	docker compose run --rm app indexator.py

index-one:
	docker compose run --rm app indexator.py --project $(PROJECT)

reindex:
	docker compose run --rm app indexator.py --force

search:
	docker compose run --rm app search_cli.py

api:
	docker compose up -d api

mcp:
	docker compose run --rm -i app -m src.mcp_server

mcp-http:
	docker compose up -d mcp

verify-model:
	docker compose run --rm app tools/verify_model.py

update-model:
	docker compose run --rm app tools/update_model.py $(ARGS)

sh:
	docker compose run --rm --entrypoint bash app

logs:
	docker compose logs -f qdrant api

venv:
	python3 -m venv .venv
	.venv/bin/pip install -r requirements-dev.txt

test:
	.venv/bin/python -m pytest

lint:
	.venv/bin/python -m ruff check .
