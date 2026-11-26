.PHONY: demo test
test:
	python -m pytest -q
demo: test
	python run_demo.py
