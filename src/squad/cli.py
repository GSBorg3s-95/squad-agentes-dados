"""Linha de comando: `squad "sua demanda"` (ou `python -m squad.cli`)."""

from __future__ import annotations

import argparse
import os
import sys
from datetime import date, datetime
from pathlib import Path

from squad.dados import gerar
from squad.grafo import Contexto, construir_grafo
from squad.workspace import Workspace

ICONES = {"tech_lead": "🧭", "engenheiro": "🛠️ ", "analista": "📊", "cientista": "🧪", "apresentador": "🎤"}


def carregar_modelo(offline: bool):
    """Usa Claude se houver ANTHROPIC_API_KEY; senão roda no modo demonstração."""
    if offline or not os.getenv("ANTHROPIC_API_KEY"):
        return None
    from langchain_anthropic import ChatAnthropic

    return ChatAnthropic(model=os.getenv("SQUAD_MODELO", "claude-sonnet-5-5"), temperature=0, max_tokens=4096)


def rodar(demanda: str, pasta_saida: Path, pasta_dados: Path, modelo=None,
          data_corte: date = date(2026, 11, 30), mostrar: bool = True) -> dict:
    if not (pasta_dados / "pedidos.csv").exists():
        gerar(pasta_dados)
    ws = Workspace(pasta=pasta_saida, pasta_dados=pasta_dados, data_corte=data_corte)
    grafo = construir_grafo()
    config = {"configurable": {"thread_id": pasta_saida.name}}
    try:
        for passo in grafo.stream({"demanda": demanda}, config, context=Contexto(ws=ws, modelo=modelo),
                                  stream_mode="updates"):
            for no, update in passo.items():
                if mostrar:
                    for linha in (update or {}).get("historico", []):
                        print(f"{ICONES.get(no, '•')} {linha}", flush=True)
        return grafo.get_state(config).values
    finally:
        ws.fechar()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Squad de dados multiagente (LangGraph)")
    p.add_argument("demanda", nargs="?", help="A demanda do negócio, em linguagem natural")
    p.add_argument("--offline", action="store_true", help="Força o modo demonstração, sem LLM")
    p.add_argument("--dados", default="data/raw", help="Pasta com clientes.csv e pedidos.csv")
    p.add_argument("--saida", default=None, help="Pasta de saída (padrão: saida/<data-hora>)")
    p.add_argument("--grafo", action="store_true", help="Imprime o grafo em Mermaid e sai")
    args = p.parse_args(argv)

    if args.grafo:
        print(construir_grafo().get_graph().draw_mermaid())
        return
    if not args.demanda:
        p.error("informe a demanda entre aspas")

    modelo = carregar_modelo(args.offline)
    print(f"Modo: {'LLM ' + modelo.model if modelo else 'demonstração (sem ANTHROPIC_API_KEY)'}\n")
    saida = Path(args.saida or f"saida/{datetime.now():%Y%m%d-%H%M%S}")
    estado = rodar(args.demanda, saida, Path(args.dados), modelo)
    print(f"\n✅ Relatório: {estado['relatorio']}")
    falhas = [t for t in estado["tarefas"] if t["status"] != "ok"]
    sys.exit(1 if falhas else 0)


if __name__ == "__main__":
    main()
