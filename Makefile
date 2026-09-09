.PHONY: all install data features train evaluate test clean

all: data features train evaluate

install:
	pip install -r requirements.txt

data:
	python -m src.download_data
	python -m src.data_processing

features:
	python -m src.features

train:
	python -m src.train

evaluate:
	python -m src.evaluate

test:
	python -m pytest tests/ -v

clean:
	rm -rf data/processed/* reports/figures/* reports/metrics/* reports/models/*
	find . -name __pycache__ -type d -exec rm -rf {} +
