.PHONY: install install-dev weights train lint format typecheck test test-unit coverage run dev-frontend docker-build docker-up down clean

PYTHON ?= python3
TORCH_INDEX := --extra-index-url https://download.pytorch.org/whl/cpu

install:  ## Runtime dependencies (CPU torch)
	$(PYTHON) -m pip install $(TORCH_INDEX) -r requirements.txt

install-dev: install  ## + dev/test tooling
	$(PYTHON) -m pip install -r requirements-dev.txt
	$(PYTHON) -m pip install -e .

weights:  ## Download YOLO detection + pose weights into ml/checkpoints
	mkdir -p ml/checkpoints
	curl -L -o ml/checkpoints/yolo11n.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt
	curl -L -o ml/checkpoints/yolo11n-pose.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-pose.pt

train:  ## Train the activity LSTM on the synthetic dataset
	$(PYTHON) -m ml.training.train_activity --dataset synthetic

lint:
	ruff check app ml tests examples scripts
	ruff format --check app ml tests

format:
	ruff format app ml tests
	ruff check --fix app ml tests

typecheck:
	mypy app ml

test:
	pytest tests/unit tests/integration

test-unit:
	pytest tests/unit

test-all:
	pytest tests

coverage:
	pytest tests/unit tests/integration --cov=app --cov=ml --cov-report=term-missing

run:  ## Start the backend on :8000 (serves frontend/dist if built)
	$(PYTHON) -m app.main

dev-frontend:
	cd frontend && npm install && npm run dev

docker-build:
	docker build -t humansense-ai:local .

docker-up:
	docker compose up --build -d

down:
	docker compose down

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov dist build *.egg-info
