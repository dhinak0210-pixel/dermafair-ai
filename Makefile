.PHONY: help install-backend install-frontend dev-backend dev-frontend test-backend test-frontend lint docker-up docker-down train-demo

help:
	@echo "DermaFair AI Makefile"
	@echo "  make install-backend   Install Python dependencies"
	@echo "  make install-frontend  Install Node.js dependencies"
	@echo "  make dev-backend       Run FastAPI backend locally"
	@echo "  make dev-frontend      Run Vite React frontend locally"
	@echo "  make train-demo        Run CPU-friendly demo dataset + training pipeline"
	@echo "  make test-backend      Run pytest suite"
	@echo "  make test-frontend     Run frontend typecheck & build"
	@echo "  make docker-up         Start full stack with Docker Compose"
	@echo "  make docker-down       Stop Docker Compose stack"

install-backend:
	python3 -m pip install -r backend/requirements.txt

install-frontend:
	cd frontend && npm install

dev-backend:
	uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000

dev-frontend:
	cd frontend && npm run dev

train-demo:
	python3 -m ml.pipelines.run_demo_pipeline

test-backend:
	pytest backend/tests tests -v

test-frontend:
	cd frontend && npm run build

lint:
	ruff check backend ml tests

docker-up:
	docker compose up --build -d

docker-down:
	docker compose down
