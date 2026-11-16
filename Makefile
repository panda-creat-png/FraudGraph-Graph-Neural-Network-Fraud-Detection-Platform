.PHONY: help install data train api dashboard test docker-up docker-down clean

PYTHON ?= python

help:
	@echo "FraudGraph Command Center"
	@echo "-------------------------"
	@echo "make install     : Install package and dependencies in editable mode"
	@echo "make data        : Generate synthetic dataset with planted crime patterns"
	@echo "make train       : Train Rule, Tabular, and GNN models with validation tuning"
	@echo "make api         : Start FastAPI server on port 8000"
	@echo "make dashboard   : Start Streamlit monitoring dashboard on port 8501"
	@echo "make test        : Run pytest test suite"
	@echo "make docker-up   : Launch API and Dashboard via Docker Compose"
	@echo "make docker-down : Stop Docker Compose services"
	@echo "make clean       : Remove temporary cache files and artifacts"

install:
	pip install --upgrade pip
	pip install -r requirements.txt
	pip install -e .

data:
	$(PYTHON) -c "from fraudgraph.data.loader import DataLoader; DataLoader().load_or_generate_synthetic(force_regenerate=True)"

train:
	$(PYTHON) -m fraudgraph.models.pipeline

api:
	uvicorn fraudgraph.api.main:app --host 0.0.0.0 --port 8000 --reload

dashboard:
	streamlit run src/fraudgraph/dashboard/app.py --server.port 8501

test:
	pytest

docker-up:
	docker compose up --build -d

docker-down:
	docker compose down

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
