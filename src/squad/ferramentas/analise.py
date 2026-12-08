"""Ferramentas do Agente Analista: SQL somente leitura e gráficos sobre a camada gold."""

from __future__ import annotations

import re
import unicodedata

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from squad.workspace import Artefato, Workspace, para_markdown  # noqa: E402

_PROIBIDO = re.compile(
    r"\b(insert|update|delete|drop|create|alter|attach|copy|export|install|load|pragma|set)\b", re.I
)

CORES = ["#38BDF8", "#34D399", "#FBBF24", "#F472B6", "#A78BFA", "#FB923C", "#94A3B8"]


def validar_sql(sql: str) -> str:
    """Só permite SELECT/WITH em uma única instrução: o analista não altera dados."""
    limpo = sql.strip().rstrip(";")
    if ";" in limpo:
        raise ValueError("Envie uma única consulta SQL.")
    if not re.match(r"^\s*(select|with)\b", limpo, re.I) or _PROIBIDO.search(limpo):
        raise ValueError("Somente consultas SELECT são permitidas para o analista.")
    return limpo


def descrever_tabelas(ws: Workspace) -> str:
    """Lista tabelas e colunas das camadas silver e gold."""
    df = ws.df(
        """
        select table_schema || '.' || table_name as tabela,
               string_agg(column_name || ' ' || lower(data_type), ', ' order by ordinal_position) as colunas
        from information_schema.columns
        where table_schema in ('silver', 'gold')
        group by 1 order by 1
        """
    )
    return para_markdown(df, 50)


def executar_sql(ws: Workspace, sql: str, titulo: str, agente: str = "analista") -> str:
    """Executa a consulta, registra o resultado como artefato e devolve em markdown."""
    sql = validar_sql(sql)
    df = ws.df(sql)
    md = para_markdown(df)
    ws.registrar(Artefato(agente, "tabela", titulo, md, sql=sql))
    return md


def grafico(ws: Workspace, sql: str, x: str, y: str, titulo: str, tipo: str = "linha",
            serie: str | None = None, agente: str = "analista") -> str:
    """Gera um gráfico (linha ou barra) a partir de uma consulta e salva em PNG."""
    sql = validar_sql(sql)
    df = ws.df(sql)
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=130)
    fig.patch.set_facecolor("#0B1220")
    ax.set_facecolor("#0B1220")
    if serie:
        for i, (nome, g) in enumerate(df.groupby(serie, sort=False)):
            _plotar(ax, g, x, y, tipo, CORES[i % len(CORES)], str(nome))
        ax.legend(frameon=False, labelcolor="#CBD5E1", fontsize=8, ncol=4)
    else:
        _plotar(ax, df, x, y, tipo, CORES[0], None)
    ax.set_axisbelow(True)
    ax.set_title(titulo, color="#E6EDF7", loc="left", fontsize=12, fontweight="bold")
    ax.tick_params(colors="#9FB0C8", labelsize=8)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color("#263652")
    ax.grid(axis="y", color="#1A2740", linewidth=0.8)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(_formato_num))
    if tipo == "barra" and len(df) > 6:
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    ascii_ = unicodedata.normalize("NFKD", titulo).encode("ascii", "ignore").decode().lower()
    nome = re.sub(r"[^a-z0-9]+", "-", ascii_).strip("-")[:60] + ".png"
    caminho = ws.pasta / "graficos" / nome
    fig.savefig(caminho, facecolor=fig.get_facecolor())
    plt.close(fig)
    ws.registrar(Artefato(agente, "grafico", titulo, str(caminho), sql=sql))
    return f"Gráfico salvo em graficos/{nome}"


def _plotar(ax, df, x, y, tipo, cor, rotulo):
    if tipo == "barra":
        ax.bar(df[x].astype(str), df[y], color=cor, label=rotulo)
    else:
        ax.plot(df[x], df[y], color=cor, linewidth=2.2, marker="o", markersize=3, label=rotulo)


def _formato_num(v, _pos):
    if abs(v) >= 1e6:
        return f"{v / 1e6:.1f} mi".replace(".", ",")
    if abs(v) >= 1e3:
        return f"{v / 1e3:.0f} mil"
    return f"{v:.0f}"
