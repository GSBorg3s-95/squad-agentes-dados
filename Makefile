.PHONY: install dados demo test lint grafo

install:
	pip install -e ".[dev]"

dados:
	python -m squad.dados

demo:
	python -m squad.cli "Quero entender como estão as vendas da loja: receita por mês e por categoria, previsão para os próximos 3 meses e quais clientes estão em risco de churn."

test:
	pytest -v

lint:
	ruff check .

grafo:
	python -m squad.cli --grafo
