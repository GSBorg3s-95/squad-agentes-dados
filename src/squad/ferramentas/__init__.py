"""Expõe as ferramentas de cada papel como tools do LangChain, ligadas a um Workspace."""

from __future__ import annotations

import json

from langchain_core.tools import BaseTool, tool

from squad.ferramentas import analise, ciencia, engenharia
from squad.workspace import Workspace


def _json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


def criar_ferramentas(ws: Workspace) -> dict[str, list[BaseTool]]:
    @tool
    def ingerir_bronze() -> str:
        """Carrega os arquivos brutos (clientes.csv, pedidos.csv) na camada bronze do DuckDB."""
        return _json(engenharia.ingerir_bronze(ws))

    @tool
    def tratar_silver() -> str:
        """Tipa, padroniza, deduplica e coloca em quarentena os pedidos inválidos (camada silver)."""
        return _json(engenharia.tratar_silver(ws))

    @tool
    def checar_qualidade() -> str:
        """Roda os testes de qualidade de dados na silver e devolve aprovados e falhas."""
        return _json(engenharia.checar_qualidade(ws))

    @tool
    def modelar_gold() -> str:
        """Cria as tabelas de consumo gold.fct_pedidos e gold.vendas_mensais."""
        return _json(engenharia.modelar_gold(ws))

    @tool
    def descrever_tabelas() -> str:
        """Lista as tabelas das camadas silver e gold com suas colunas e tipos."""
        return analise.descrever_tabelas(ws)

    @tool
    def executar_sql(sql: str, titulo: str) -> str:
        """Executa uma consulta SELECT (DuckDB) e registra o resultado no relatório com o título dado.
        Use gold.fct_pedidos (um pedido entregue por linha, com valor_liquido) e gold.vendas_mensais."""
        return analise.executar_sql(ws, sql, titulo)

    @tool
    def gerar_grafico(sql: str, x: str, y: str, titulo: str, tipo: str = "linha", serie: str = "") -> str:
        """Gera um gráfico PNG a partir de uma consulta SELECT. tipo: 'linha' ou 'barra'.
        `serie` (opcional) é a coluna que separa as linhas/cores."""
        return analise.grafico(ws, sql, x, y, titulo, tipo, serie or None)

    @tool
    def prever_receita(meses: int = 3) -> str:
        """Prevê a receita líquida mensal dos próximos `meses` (1 a 12) e informa o erro do backtest."""
        return _json(ciencia.prever_receita(ws, meses))

    @tool
    def prever_churn(janela_dias: int = 90) -> str:
        """Treina e aplica um modelo de risco de churn e estima a receita em risco."""
        return _json(ciencia.prever_churn(ws, janela_dias))

    return {
        "engenheiro": [ingerir_bronze, tratar_silver, checar_qualidade, modelar_gold],
        "analista": [descrever_tabelas, executar_sql, gerar_grafico],
        "cientista": [descrever_tabelas, prever_receita, prever_churn],
    }
