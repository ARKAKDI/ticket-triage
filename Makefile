.PHONY: test eval batch

test:
	python -m pytest -q

eval:
	python -m triage eval

batch:
	python -m triage batch data/tickets_labeled.jsonl
