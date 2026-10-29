.PHONY: install lint test train pipeline dashboard api up

install:
	pip install -e ".[dev]"

lint:
	ruff check src tests app
	ruff format --check src tests app

test:
	pytest -q

train:
	smog train

pipeline:
	smog pipeline

dashboard:
	streamlit run app/dashboard.py

api:
	uvicorn smog.api:app --reload

up:
	docker compose up --build
