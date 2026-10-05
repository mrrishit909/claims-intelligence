export DATABASE_URL ?= postgresql://app:app-dev-only@127.0.0.1:55105/app
PY = ./venv/bin/python
BASE = http://127.0.0.1:8105

bootstrap:      ## local virtualenv + database container
	python3 -m venv venv && ./venv/bin/pip install -q -r requirements-dev.txt
	docker compose up -d db
seed:           ## migrate and load the synthetic world (no-op if already seeded)
	$(PY) -m ci.seed --if-empty
dev:            ## API with reload on :8105, jobs run by a local worker
	($(PY) -m core.jobs ci.api &) && $(PY) -m uvicorn ci.api:app --reload --port 8105
test:
	$(PY) -m pytest --cov=ci --cov=core --cov-report=term-missing
demo:           ## the full stack in Docker, then the six-step scenario against it
	docker compose up --build -d --wait && $(PY) -m core.scenario $(BASE)
load-test:      ## run `make demo` first; reads the demo claim
	$(PY) -m core.loadtest $(BASE) acme-adjuster-demo 32 10 "GET /v1/claims/$(CLAIM)/estimate" "GET /v1/claims/$(CLAIM)/fraud" "GET /v1/claims/$(CLAIM)/damage"
reset:          ## drop all data (volume included)
	docker compose down -v
.PHONY: bootstrap seed dev test demo load-test reset
