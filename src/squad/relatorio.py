"""Agente Apresentador: junta os artefatos do squad em um relatório Markdown."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import numpy as np
from langchain_core.language_models import BaseChatModel

from squad.agentes import resumo_executivo
from squad.workspace import Workspace, br

TITULOS = {
    "engenheiro": "🛠️ Engenharia de dados",
    "analista": "📊 Análise",
    "cientista": "🧪 Ciência de dados",
}


def _br(v) -> str:
    if isinstance(v, bool):
        return "sim" if v else "não"
    if isinstance(v, (int, float, Decimal, np.number)):
        return br(v, 0 if float(v).is_integer() else 2)
    if isinstance(v, dict):
        return ", ".join(f"{k}: {_br(x)}" for k, x in v.items()) or "nenhuma"
    return str(v)


def montar_relatorio(estado: dict, ws: Workspace, modelo: BaseChatModel | None) -> Path:
    tarefas = estado.get("tarefas", [])
    resultados = "\n".join(f"- {t['agente']} ({t['status']}): {t['resumo']}" for t in tarefas)
    resumo = resumo_executivo(estado["demanda"], resultados, modelo)
    if resumo is None:  # modo demonstração: o resumo é a fala de cada especialista
        resumo = "\n".join(f"- **{t['agente'].capitalize()}:** {t['resumo']}" for t in tarefas)

    linhas = [
        "# Relatório do Squad de Dados",
        "",
        f"> **Demanda:** {estado['demanda']}",
        "",
        f"**Entendimento do Tech Lead:** {estado.get('entendimento', '')}",
        "",
        f"_Modo: {'LLM (' + getattr(modelo, 'model', 'modelo') + ')' if modelo else 'demonstração, sem LLM'}"
        f" · Dados até {ws.data_corte:%d/%m/%Y}_",
        "",
        "## Resumo executivo",
        "",
        resumo,
        "",
        "## Como o squad trabalhou",
        "",
        "| # | agente | tarefa delegada pelo Tech Lead | status | tentativas |",
        "|---|---|---|---|---|",
        *[f"| {n} | {t['agente']} | {t['objetivo']} | {t['status']} | {t['tentativas']} |"
          for n, t in enumerate(tarefas, 1)],
        f"| {len(tarefas) + 1} | apresentador | Consolidar o relatório | ok | 1 |",
    ]
    for papel, titulo in TITULOS.items():
        artefatos = ws.do_agente(papel)
        if not artefatos:
            continue
        linhas += ["", f"## {titulo}", ""]
        for a in artefatos:
            linhas += [f"### {a.titulo}", ""]
            if a.tipo == "grafico":
                linhas.append(f"![{a.titulo}](graficos/{Path(a.conteudo).name})")
            elif a.tipo == "metricas":
                linhas += [f"- **{k}:** {_br(v)}" for k, v in a.conteudo.items()]
            else:
                linhas.append(str(a.conteudo))
            if a.sql:
                linhas += ["", "<details><summary>SQL</summary>", "", "```sql", a.sql, "```", "", "</details>"]
            linhas.append("")

    destino = ws.pasta / "relatorio.md"
    destino.write_text("\n".join(linhas).rstrip() + "\n", encoding="utf-8")
    ws.salvar_manifesto()
    return destino
