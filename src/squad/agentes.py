"""Os agentes do squad: Tech Lead (supervisor), Engenheiro, Analista, Cientista e Apresentador.

Cada especialista funciona em dois modos:
- **LLM** (com ANTHROPIC_API_KEY): um agente ReAct do LangChain decide quais ferramentas chamar.
- **Demonstração** (sem chave): um roteiro fixo chama as mesmas ferramentas, para qualquer pessoa
  rodar o projeto e para os testes automatizados serem determinísticos.
"""

from __future__ import annotations

import re
from typing import Literal

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from squad.ferramentas import analise, ciencia, criar_ferramentas, engenharia
from squad.workspace import Artefato, Workspace, br

Papel = Literal["engenheiro", "analista", "cientista"]

# ------------------------------------------------------------------ prompts

PROMPT_TECH_LEAD = """Você é o Tech Lead de um squad de dados de uma loja online.
Recebe demandas do negócio em linguagem natural e divide em tarefas para o time:
- engenheiro: ingestão, tratamento, qualidade de dados e modelagem (bronze, silver, gold no DuckDB).
- analista: KPIs, consultas SQL, cortes por mês, categoria, UF e canal, gráficos.
- cientista: previsão de receita e modelo de risco de churn de clientes.
Regras: o engenheiro sempre vem primeiro se a camada gold ainda não existir. Só inclua o cientista
se a demanda pedir previsão, risco, churn ou modelo. Escreva objetivos curtos e verificáveis."""

PROMPTS = {
    "engenheiro": """Você é o Engenheiro de Dados do squad. Prepare a base para o time:
carregue a bronze, trate a silver, rode os testes de qualidade e crie a gold, nessa ordem.
Ao final, resuma em 3 linhas o que foi carregado, o que foi tratado e se a qualidade passou.""",
    "analista": """Você é o Analista de Dados do squad. Use descrever_tabelas para conhecer o schema e
responda ao objetivo com consultas SQL (DuckDB) sobre a camada gold. Registre cada resultado com um
título claro e gere ao menos um gráfico. Valores em reais; receita = soma de valor_liquido.
Ao final, escreva 3 a 5 achados objetivos com números.""",
    "cientista": """Você é o Cientista de Dados do squad. Use as ferramentas de previsão e churn conforme
o objetivo. Informe sempre a métrica de validação (MAPE ou AUC) e explique o resultado em linguagem de
negócio, em até 5 linhas.""",
}

PROMPT_APRESENTADOR = """Você é o Apresentador do squad. Escreva um resumo executivo em português para
um gestor, com no máximo 6 bullets, usando só os números dos resultados abaixo. Comece pela resposta à
demanda e termine com uma recomendação prática. Não invente números."""


# ------------------------------------------------------------------ plano do Tech Lead


class Tarefa(BaseModel):
    agente: Papel = Field(description="Quem executa a tarefa")
    objetivo: str = Field(description="O que precisa ser entregue, em uma frase")


class Plano(BaseModel):
    entendimento: str = Field(description="A demanda reescrita em uma frase, do ponto de vista do negócio")
    tarefas: list[Tarefa]


_RE_CIENCIA = re.compile(r"previs|forecast|próxim|proxim|projeç|projec|churn|risco|perder|retenç|modelo", re.I)
_RE_ANALISE = re.compile(r"receita|venda|ticket|categoria|uf\b|estado|canal|kpi|indicador|mês|mes|anális|analis",
                         re.I)


def planejar_regras(demanda: str, gold_pronta: bool) -> Plano:
    tarefas: list[Tarefa] = []
    if not gold_pronta:
        tarefas.append(Tarefa(agente="engenheiro",
                              objetivo="Preparar a base: carga bronze, tratamento e qualidade na silver, gold"))
    if _RE_ANALISE.search(demanda) or not _RE_CIENCIA.search(demanda):
        cortes = [c for c, r in (("mês", r"m[eê]s"), ("categoria", r"categoria"), ("UF", r"uf\b|estado"),
                                  ("canal", r"canal")) if re.search(r, demanda, re.I)]
        tarefas.append(Tarefa(agente="analista", objetivo="KPIs de vendas dos últimos 12 meses"
                              + (f" e receita por {', '.join(cortes)}" if cortes else "") + ", com gráficos"))
    if _RE_CIENCIA.search(demanda):
        pedidos = []
        if re.search(r"previs|forecast|próxim|proxim|projeç|projec", demanda, re.I):
            m = re.search(r"(\d+)\s*mes", demanda)
            pedidos.append(f"prever a receita dos próximos {m.group(1) if m else 3} meses")
        if re.search(r"churn|risco|perder|retenç", demanda, re.I):
            pedidos.append("estimar o risco de churn e a receita em risco")
        tarefas.append(Tarefa(agente="cientista", objetivo=(" e ".join(pedidos) or "prever a receita").capitalize()))
    nomes = {"engenheiro": "preparar e validar a base", "analista": "medir receita e KPIs",
             "cientista": "modelar previsão e/ou risco de churn"}
    entendimento = "Plano por regras (modo demonstração): " + ", ".join(nomes[t.agente] for t in tarefas) + "."
    return Plano(entendimento=entendimento, tarefas=tarefas)


def planejar(demanda: str, ws: Workspace, modelo: BaseChatModel | None) -> Plano:
    gold_pronta = ws.tabela_existe("gold.fct_pedidos")
    if modelo is None:
        return planejar_regras(demanda, gold_pronta)
    plano: Plano = modelo.with_structured_output(Plano).invoke(
        [SystemMessage(PROMPT_TECH_LEAD), HumanMessage(f"Demanda: {demanda}\nGold já existe: {gold_pronta}")]
    )
    # guardrail: ninguém analisa dado que ainda não foi preparado
    if not gold_pronta and (not plano.tarefas or plano.tarefas[0].agente != "engenheiro"):
        plano.tarefas = [t for t in plano.tarefas if t.agente != "engenheiro"]
        plano.tarefas.insert(0, Tarefa(agente="engenheiro", objetivo="Preparar a base até a camada gold"))
    return plano


# ------------------------------------------------------------------ roteiros do modo demonstração


def roteiro_engenheiro(ws: Workspace, objetivo: str) -> str:
    carga = engenharia.ingerir_bronze(ws)
    silver = engenharia.tratar_silver(ws)
    dq = engenharia.checar_qualidade(ws)
    gold = engenharia.modelar_gold(ws)
    quarentena = sum(silver["quarentena"].values())
    return (
        f"Carreguei {br(carga['pedidos'])} pedidos e {br(carga['clientes'])} clientes na bronze. "
        f"Na silver removi {silver['duplicatas_removidas']} duplicatas e mandei {quarentena} pedidos para "
        f"quarentena. Qualidade: {dq['aprovados']}/{dq['total']} testes aprovados. "
        f"Gold pronta com {len(gold)} tabelas."
    )


SQL_KPIS = """
with base as (
  select *, data_pedido > date '{corte}' - interval 365 day as ult_12m,
            data_pedido > date '{corte}' - interval 730 day
              and data_pedido <= date '{corte}' - interval 365 day as ant_12m
  from gold.fct_pedidos
)
select round(sum(valor_liquido) filter (ult_12m), 2) as receita_12m,
       round(sum(valor_liquido) filter (ant_12m), 2) as receita_12m_anterior,
       round(100 * (sum(valor_liquido) filter (ult_12m) / sum(valor_liquido) filter (ant_12m) - 1), 1)
         as crescimento_pct,
       count(*) filter (ult_12m) as pedidos_12m,
       round(avg(valor_liquido) filter (ult_12m), 2) as ticket_medio_12m,
       count(distinct cliente_id) filter (ult_12m) as clientes_ativos_12m
from base
"""


def roteiro_analista(ws: Workspace, objetivo: str) -> str:
    corte = ws.data_corte.isoformat()
    kpis = ws.df(analise.validar_sql(SQL_KPIS.format(corte=corte))).iloc[0].to_dict()
    ws.registrar(Artefato("analista", "metricas", "Indicadores dos últimos 12 meses", kpis,
                          sql=SQL_KPIS.format(corte=corte).strip()))
    sql_mensal = "select mes, sum(valor_liquido) as receita from gold.fct_pedidos group by 1 order by 1"
    analise.grafico(ws, sql_mensal, "mes", "receita", "Receita líquida por mês (R$)")
    achados = [
        f"receita dos últimos 12 meses de R$ {br(kpis['receita_12m'])} "
        f"({'+' if kpis['crescimento_pct'] >= 0 else ''}{br(kpis['crescimento_pct'], 1)}% sobre os 12 anteriores)",
        f"ticket médio de R$ {br(kpis['ticket_medio_12m'], 2)} e {br(kpis['clientes_ativos_12m'])} clientes ativos",
    ]
    filtro_12m = f"data_pedido > date '{corte}' - interval 365 day"
    if re.search(r"categoria", objetivo, re.I) or not re.search(r"uf\b|estado|canal", objetivo, re.I):
        sql = (f"select categoria, sum(valor_liquido) as receita, count(*) as pedidos, "
               f"avg(valor_liquido) as ticket_medio, "
               f"100 * sum(valor_liquido) / sum(sum(valor_liquido)) over () as participacao_pct "
               f"from gold.fct_pedidos where {filtro_12m} group by 1 order by receita desc")
        analise.executar_sql(ws, sql, "Receita por categoria (últimos 12 meses)")
        top = ws.df(sql).iloc[0]
        achados.append(f"{top['categoria']} lidera com {br(top['participacao_pct'])}% da receita")
        analise.grafico(ws, sql, "categoria", "receita", "Receita por categoria, últimos 12 meses (R$)",
                        tipo="barra")
    if re.search(r"uf\b|estado|regi", objetivo, re.I):
        sql = (f"select uf, sum(valor_liquido) as receita, count(distinct cliente_id) as clientes "
               f"from gold.fct_pedidos where {filtro_12m} group by 1 order by receita desc limit 10")
        analise.executar_sql(ws, sql, "Top 10 UFs por receita (últimos 12 meses)")
    if re.search(r"canal", objetivo, re.I):
        sql = (f"select canal, sum(valor_liquido) as receita, avg(valor_liquido) as ticket_medio "
               f"from gold.fct_pedidos where {filtro_12m} group by 1 order by receita desc")
        analise.executar_sql(ws, sql, "Receita por canal (últimos 12 meses)")
    return "Principais números: " + "; ".join(achados) + "."


def roteiro_cientista(ws: Workspace, objetivo: str) -> str:
    partes = []
    if re.search(r"previs|forecast|próxim|proxim|projeç|projec", objetivo, re.I) or not re.search(
        r"churn|risco|perder|retenç", objetivo, re.I
    ):
        m = re.search(r"(\d+)\s*mes", objetivo)
        prev = ciencia.prever_receita(ws, int(m.group(1)) if m else 3)
        total = sum(prev["previsao"].values())
        partes.append(
            f"previsão de R$ {br(total)} para os próximos {len(prev['previsao'])} meses "
            f"(erro médio de {br(prev['mape_backtest_3m_pct'], 1)}% no backtest)"
        )
    if re.search(r"churn|risco|perder|retenç", objetivo, re.I):
        ch = ciencia.prever_churn(ws)
        partes.append(
            f"{br(ch['clientes_risco_alto'])} clientes com risco alto de churn e R$ "
            f"{br(ch['receita_12m_em_risco'])} de receita anual em risco (AUC {br(ch['auc_teste'], 2)})"
        )
    texto = "; ".join(partes)
    return texto[0].upper() + texto[1:] + "."


ROTEIROS = {"engenheiro": roteiro_engenheiro, "analista": roteiro_analista, "cientista": roteiro_cientista}


# ------------------------------------------------------------------ execução de um especialista


def executar_especialista(papel: Papel, objetivo: str, demanda: str, contexto: str, ws: Workspace,
                          modelo: BaseChatModel | None) -> str:
    if modelo is None:
        return ROTEIROS[papel](ws, f"{objetivo}. {demanda}")
    agente = create_agent(modelo, criar_ferramentas(ws)[papel], system_prompt=PROMPTS[papel], name=papel)
    pedido = (
        f"Demanda original: {demanda}\nSua tarefa: {objetivo}\n"
        f"O que o squad já entregou:\n{contexto or '(nada ainda)'}"
    )
    saida = agente.invoke({"messages": [HumanMessage(pedido)]}, {"recursion_limit": 30})
    return str(saida["messages"][-1].content).strip()


def resumo_executivo(demanda: str, resultados: str, modelo: BaseChatModel | None) -> str | None:
    if modelo is None:
        return None
    resp = modelo.invoke([SystemMessage(PROMPT_APRESENTADOR),
                          HumanMessage(f"Demanda: {demanda}\n\nResultados do squad:\n{resultados}")])
    return str(resp.content).strip()
