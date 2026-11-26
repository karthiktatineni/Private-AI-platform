.PHONY: demo test
test:
	python -m pytest -q
demo:
	python run_demo.py
