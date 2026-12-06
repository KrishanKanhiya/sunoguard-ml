.PHONY: lint format typecheck test smoke api-dev api-test compose-up frontend-dev frontend-build frontend-test frontend-e2e gen-api contract-check download manifest splits features train evaluate export report pipeline clean

PYTHON ?= python
CONFIG ?= configs/base.yaml

lint:
	$(PYTHON) -m ruff check src tests

format:
	$(PYTHON) -m black src tests

typecheck:
	$(PYTHON) -m mypy src tests

test:
	$(PYTHON) -m pytest tests

smoke:
	$(PYTHON) -m pytest tests -k smoke

download:
	$(PYTHON) -m sunoguard.cli download --config $(CONFIG)

manifest:
	$(PYTHON) -m sunoguard.cli build-manifest --config $(CONFIG)

splits:
	$(PYTHON) -m sunoguard.cli make-splits --config $(CONFIG)

features:
	$(PYTHON) -m sunoguard.cli extract-features --config $(CONFIG)

train:
	$(PYTHON) -m sunoguard.cli train --config $(CONFIG)

evaluate:
	$(PYTHON) -m sunoguard.cli evaluate --config $(CONFIG)

export:
	$(PYTHON) -m sunoguard.cli export --config $(CONFIG)

report:
	$(PYTHON) -m sunoguard.cli report --config $(CONFIG)

pipeline: manifest splits features train evaluate export report

fan-slider-prep:
	$(PYTHON) -m sunoguard.cli build-manifest --config configs/fan_slider_6db.yaml
	$(PYTHON) -m sunoguard.cli make-splits --config configs/fan_slider_6db.yaml
	$(PYTHON) -m sunoguard.cli extract-features --config configs/fan_slider_6db.yaml
	$(PYTHON) -m sunoguard.cli extract-features --config configs/experiments/fan_slider_dense_ae_per_type.yaml

fan-slider-train:
	$(PYTHON) -m sunoguard.cli train --config configs/fan_slider_6db.yaml
	$(PYTHON) -m sunoguard.cli evaluate --config configs/fan_slider_6db.yaml
	$(PYTHON) -m sunoguard.cli export --config configs/fan_slider_6db.yaml
	$(PYTHON) -m sunoguard.cli report --config configs/fan_slider_6db.yaml

api-dev:
	uvicorn --app-dir ../backend sunoguard_api.main:get_app --factory --host 127.0.0.1 --port 8000 --reload

api-test:
	pytest -v tests/test_api.py

compose-up:
	docker compose -f ../backend/docker-compose.yml up --build

frontend-dev:
	cd ../frontend && npm run dev

frontend-build:
	cd ../frontend && npm run build

frontend-test:
	cd ../frontend && npm test

frontend-e2e:
	cd ../frontend && npm run e2e

gen-api:
	$(PYTHON) scripts/export_openapi.py
	cd ../frontend && npm run gen:api

contract-check:
	$(PYTHON) scripts/check_openapi_contract.py

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache build dist *.egg-info
