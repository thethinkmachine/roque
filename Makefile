install:
	pip install -e '.[dev]'

lint:
	ruff check .

test:
	pytest

validate:
	roque validate --config configs/default.yaml
