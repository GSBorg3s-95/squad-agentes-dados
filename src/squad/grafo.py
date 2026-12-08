"""Grafo LangGraph do squad, no padrão supervisor.

    START -> tech_lead -> (engenheiro | analista | cientista) -> tech_lead -> ... -> apresentador -> END

O Tech Lead planeja, distribui uma tarefa por vez, revisa o que voltou (refaz uma vez se deu erro)
e, quando o plano termina, chama o Apresentador.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Annotated, Literal, TypedDict

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command

from squad.agentes import executar_especialista, planejar
from squad.relatorio import montar_relatorio
from squad.workspace import Workspace

MAX_TENTATIVAS = 2


class Estado(TypedDict, total=False):
    demanda: str
    entendimento: str
    tarefas: list[dict]  # {agente, objetivo, status, resumo, tentativas}
    historico: Annotated[list[str], operator.add]
    relatorio: str


@dataclass
class Contexto:
    ws: Workspace
    modelo: BaseChatModel | None = None


def _proxima(tarefas: list[dict]) -> int | None:
    return next((i for i, t in enumerate(tarefas) if t["status"] in ("pendente", "erro")), None)


def tech_lead(estado: Estado, runtime: Runtime[Contexto]) -> Command[
    Literal["engenheiro", "analista", "cientista", "apresentador"]
]:
    ctx = runtime.context
    if not estado.get("tarefas"):
        plano = planejar(estado["demanda"], ctx.ws, ctx.modelo)
        tarefas = [
            {"agente": t.agente, "objetivo": t.objetivo, "status": "pendente", "resumo": "", "tentativas": 0}
            for t in plano.tarefas
        ]
        quem = " → ".join(t["agente"] for t in tarefas)
        return Command(
            update={"entendimento": plano.entendimento, "tarefas": tarefas,
                    "historico": [f"tech_lead: entendi a demanda e montei o plano ({quem} → apresentador)"]},
            goto=tarefas[0]["agente"] if tarefas else "apresentador",
        )

    tarefas = [dict(t) for t in estado["tarefas"]]
    i = _proxima(tarefas)
    # tarefa com erro: tenta de novo até MAX_TENTATIVAS, depois segue sem ela
    while i is not None and tarefas[i]["status"] == "erro" and tarefas[i]["tentativas"] >= MAX_TENTATIVAS:
        tarefas[i]["status"] = "falhou"
        if tarefas[i]["agente"] == "engenheiro":  # sem base pronta, ninguém analisa nada
            for t in tarefas[i + 1:]:
                t["status"] = "cancelada"
        i = _proxima(tarefas)
    if i is None:
        fim = "tech_lead: plano concluído, chamando o apresentador"
        return Command(update={"tarefas": tarefas, "historico": [fim]}, goto="apresentador")
    acao = "pedi para refazer" if tarefas[i]["status"] == "erro" else "deleguei"
    return Command(
        update={"tarefas": tarefas, "historico": [f"tech_lead: {acao} para {tarefas[i]['agente']}"]},
        goto=tarefas[i]["agente"],
    )


def _no_especialista(papel: str):
    def no(estado: Estado, runtime: Runtime[Contexto]) -> Command[Literal["tech_lead"]]:
        ctx = runtime.context
        tarefas = [dict(t) for t in estado["tarefas"]]
        i = _proxima(tarefas)
        tarefa = tarefas[i]
        assert tarefa["agente"] == papel, f"{papel} recebeu tarefa de {tarefa['agente']}"
        contexto = "\n".join(f"- {t['agente']}: {t['resumo']}" for t in tarefas if t["status"] == "ok")
        tarefa["tentativas"] += 1
        try:
            tarefa["resumo"] = executar_especialista(
                papel, tarefa["objetivo"], estado["demanda"], contexto, ctx.ws, ctx.modelo
            )
            tarefa["status"] = "ok"
        except Exception as erro:  # o Tech Lead decide se refaz
            tarefa["status"], tarefa["resumo"] = "erro", f"{type(erro).__name__}: {erro}"
        return Command(update={"tarefas": tarefas, "historico": [f"{papel}: {tarefa['resumo']}"]},
                       goto="tech_lead")

    no.__name__ = papel
    return no


def apresentador(estado: Estado, runtime: Runtime[Contexto]) -> dict:
    caminho = montar_relatorio(estado, runtime.context.ws, runtime.context.modelo)
    return {"relatorio": str(caminho), "historico": [f"apresentador: relatório pronto em {caminho.name}"]}


def construir_grafo(checkpointer=None):
    g = StateGraph(Estado, context_schema=Contexto)
    g.add_node("tech_lead", tech_lead)
    for papel in ("engenheiro", "analista", "cientista"):
        g.add_node(papel, _no_especialista(papel))
    g.add_node("apresentador", apresentador)
    g.add_edge(START, "tech_lead")
    g.set_finish_point("apresentador")
    return g.compile(checkpointer=checkpointer or InMemorySaver())
