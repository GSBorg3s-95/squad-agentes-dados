"""Área de trabalho compartilhada pelo squad: banco DuckDB, artefatos e log de execução."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd


@dataclass
class Artefato:
    agente: str
    tipo: str  # "tabela" | "grafico" | "metricas" | "texto"
    titulo: str
    conteudo: Any = None  # markdown, dict ou caminho do PNG
    sql: str | None = None


@dataclass
class Workspace:
    pasta: Path
    pasta_dados: Path
    data_corte: date = date(2026, 11, 30)
    artefatos: list[Artefato] = field(default_factory=list)
    _con: duckdb.DuckDBPyConnection | None = None

    def __post_init__(self) -> None:
        self.pasta.mkdir(parents=True, exist_ok=True)
        (self.pasta / "graficos").mkdir(exist_ok=True)

    @property
    def con(self) -> duckdb.DuckDBPyConnection:
        if self._con is None:
            self._con = duckdb.connect(str(self.pasta / "squad.duckdb"))
        return self._con

    def df(self, sql: str, params: list | None = None) -> pd.DataFrame:
        return self.con.execute(sql, params or []).df()

    def tabela_existe(self, nome: str) -> bool:
        schema, tabela = nome.split(".")
        n = self.con.execute(
            "select count(*) from information_schema.tables where table_schema = ? and table_name = ?",
            [schema, tabela],
        ).fetchone()[0]
        return n > 0

    def registrar(self, artefato: Artefato) -> Artefato:
        self.artefatos.append(artefato)
        return artefato

    def do_agente(self, agente: str) -> list[Artefato]:
        return [a for a in self.artefatos if a.agente == agente]

    def salvar_manifesto(self) -> Path:
        destino = self.pasta / "artefatos.json"
        dados = [a.__dict__ for a in self.artefatos]
        destino.write_text(json.dumps(dados, ensure_ascii=False, indent=2, default=_json_default))
        return destino

    def fechar(self) -> None:
        if self._con is not None:
            self._con.close()
            self._con = None


def _json_default(o: Any) -> Any:
    if isinstance(o, (date, datetime, Path)):
        return str(o)
    return repr(o)


def br(v: float | int, casas: int = 0) -> str:
    """Formata número no padrão brasileiro: 1.234.567,89."""
    return f"{float(v):,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def para_markdown(df: pd.DataFrame, max_linhas: int = 20) -> str:
    if df.empty:
        return "_(sem linhas)_"
    df = df.head(max_linhas).copy()
    alinhamento = []
    for col in df.columns:
        alinhamento.append("left")
        valores = df[col].dropna()
        if len(valores) and all(isinstance(v, (int, float, Decimal, np.number)) for v in valores):
            inteiro = all(float(v).is_integer() for v in valores)
            df[col] = df[col].map(lambda v, i=inteiro: "" if pd.isna(v) else br(v, 0 if i else 2))
            alinhamento[-1] = "right"
    return df.to_markdown(index=False, colalign=alinhamento, disable_numparse=True)
