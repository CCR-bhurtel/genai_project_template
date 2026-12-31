.PHONY: install fmt lint typecheck test unit contract integration integration-live chaos eval-ci eval-nightly evals up down run worker-agent worker-ingest worker-reaper worker-reconcile worker-retention validate-config migrate docker k8s-render check

PY ?= .venv/bin/python
UV ?= uv

install:
	$(UV) venv --python 3.12 .venv
	$(UV) pip install --python $(PY) -e ".[dev]"

fmt:
	$(PY) -m ruff format src tests evals workers examples
	$(PY) -m ruff check --fix src tests evals workers examples

lint:
	$(PY) -m ruff check src tests evals workers examples

typecheck:
	$(PY) -m mypy

test: unit contract

unit:
	$(PY) -m pytest tests/unit -q

contract:
	$(PY) -m pytest tests/contract -q

contract-tests: contract

integration:
	$(PY) -m pytest tests/integration -q

chaos:
	$(PY) -m pytest tests/chaos -q

eval-ci:
	$(PY) -m evals.runners.ci_gate --suites retrieval_only,agent_guards --label ci --baseline

eval-nightly:
	$(PY) -m evals.runners.ci_gate --suites retrieval_only,agent_guards,deepeval_rag --label nightly --baseline

# Dataset / run / config versioning, offline on SQLite:  make evals ARGS="datasets list"
evals:
	$(PY) -m evals.cli $(ARGS)

validate-config:
	for env in local staging prod; do GENAI_ENV=$$env $(PY) -m genai_platform.adapters.inbound.cli.main validate-config || exit 1; done

up:
	docker compose up -d --wait

down:
	docker compose down -v

run:
	$(PY) -m uvicorn genai_platform.adapters.inbound.http.fastapi.app:create_default_app --factory --reload --port 8000 --timeout-graceful-shutdown 20

worker-agent:
	$(PY) -m workers.agent_worker

worker-ingest:
	$(PY) -m workers.ingest_worker

worker-reaper:
	$(PY) -m workers.reaper_worker

worker-reconcile:
	$(PY) -m workers.reconciliation_worker

worker-retention:
	$(PY) -m workers.retention_worker

migrate:
	$(PY) -m genai_platform.adapters.inbound.cli.main migrate upgrade

# Integration tests against live services. Start them with `make up` (or any pgvector/Redis) first.
PG_DSN ?= postgresql://genai:local-only@localhost:5432/genai
REDIS_URL ?= redis://localhost:6379/0
integration-live:
	PG_DSN=$(PG_DSN) REDIS_URL=$(REDIS_URL) $(PY) -m pytest tests/integration -q

IMAGE ?= genai-platform
docker:
	docker build --target api -t $(IMAGE)-api:dev .
	docker build --target worker -t $(IMAGE)-worker:dev .

k8s-render:
	for o in staging prod; do kubectl kustomize deploy/k8s/overlays/$$o > /dev/null && echo "$$o ok" || exit 1; done

check: lint typecheck unit contract chaos

.PHONY: install-examples ui
install-examples:
	$(UV) pip install --python $(PY) -e ".[dev,examples]"

ui:
	$(PY) -m streamlit run examples/app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
