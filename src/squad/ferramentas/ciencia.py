"""Ferramentas do Agente Cientista de Dados: previsão de receita e risco de churn."""

from __future__ import annotations

from datetime import timedelta

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import GradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from squad.workspace import Artefato, Workspace, br, para_markdown  # noqa: E402

# ---------------------------------------------------------------- previsão de receita


def _matriz(meses: pd.Series, t: np.ndarray) -> np.ndarray:
    m = pd.to_datetime(meses).dt.month.to_numpy()
    return np.column_stack([t, (m == 11).astype(float), (m == 12).astype(float)])


def prever_receita(ws: Workspace, meses: int = 3) -> dict:
    """Prevê a receita líquida dos próximos meses com regressão (tendência + sazonalidade
    de novembro/dezembro) e mede o erro com backtest nos últimos 3 meses conhecidos."""
    meses = max(1, min(int(meses), 12))
    serie = ws.df("select mes, sum(valor_liquido) as receita from gold.fct_pedidos group by 1 order by 1")
    serie["mes"] = pd.to_datetime(serie["mes"])
    serie["receita"] = serie["receita"].astype(float)
    t = np.arange(len(serie), dtype=float)
    x, y = _matriz(serie["mes"], t), serie["receita"].to_numpy()

    # backtest: treina sem os 3 últimos meses e compara com o real
    h = 3
    bt = LinearRegression().fit(x[:-h], y[:-h])
    prev_bt = bt.predict(x[-h:])
    mape = float(np.mean(np.abs(prev_bt - y[-h:]) / y[-h:]) * 100)

    modelo = LinearRegression().fit(x, y)
    futuros = pd.date_range(serie["mes"].iloc[-1] + pd.offsets.MonthBegin(1), periods=meses, freq="MS")
    t_fut = np.arange(len(serie), len(serie) + meses, dtype=float)
    prev = modelo.predict(_matriz(pd.Series(futuros), t_fut))
    resid = y - modelo.predict(x)
    margem = 1.96 * resid.std(ddof=x.shape[1] + 1)

    tabela = pd.DataFrame(
        {
            "mes": futuros.strftime("%Y-%m"),
            "receita_prevista": prev.round(0),
            "limite_inferior": (prev - margem).round(0),
            "limite_superior": (prev + margem).round(0),
        }
    )
    ws.registrar(Artefato("cientista", "tabela", f"Previsão de receita: próximos {meses} meses",
                          para_markdown(tabela)))

    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=130)
    fig.patch.set_facecolor("#0B1220")
    ax.set_facecolor("#0B1220")
    ax.plot(serie["mes"], y / 1e3, color="#38BDF8", linewidth=2.2, marker="o", markersize=3, label="real")
    ax.plot(futuros, prev / 1e3, color="#34D399", linewidth=2.2, linestyle="--", marker="o",
            markersize=4, label="previsão")
    ax.fill_between(futuros, (prev - margem) / 1e3, (prev + margem) / 1e3, color="#34D399", alpha=0.15)
    ax.set_title("Receita líquida mensal (R$ mil): real e previsão", color="#E6EDF7", loc="left",
                 fontsize=12, fontweight="bold")
    ax.tick_params(colors="#9FB0C8", labelsize=8)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color("#263652")
    ax.grid(axis="y", color="#1A2740", linewidth=0.8)
    ax.legend(frameon=False, labelcolor="#CBD5E1", fontsize=9)
    fig.tight_layout()
    caminho = ws.pasta / "graficos" / "previsao-receita.png"
    fig.savefig(caminho, facecolor=fig.get_facecolor())
    plt.close(fig)
    ws.registrar(Artefato("cientista", "grafico", "Receita mensal: real e previsão", str(caminho)))

    resultado = {
        "modelo": "Regressão linear: tendência + efeito Black Friday/Natal",
        "mape_backtest_3m_pct": round(mape, 1),
        "previsao": dict(zip(tabela["mes"], tabela["receita_prevista"].astype(float), strict=True)),
    }
    ws.registrar(Artefato("cientista", "metricas", "Qualidade do modelo de previsão", {
        "modelo": resultado["modelo"], "erro médio no backtest (MAPE)": f"{br(mape, 1)}%"}))
    return resultado


# ---------------------------------------------------------------- churn


def _features(ws: Workspace, corte: str) -> pd.DataFrame:
    return ws.df(
        f"""
        select cliente_id,
               date_diff('day', max(data_pedido), date '{corte}') as recencia_dias,
               count(*) as frequencia,
               sum(valor_liquido) as valor_total,
               avg(valor_liquido) as ticket_medio,
               count(distinct categoria) as categorias,
               avg(case when canal = 'app' then 1 else 0 end) as pct_app,
               date_diff('day', min(data_pedido), date '{corte}') as dias_de_casa,
               sum(case when data_pedido > date '{corte}' - interval 90 day then 1 else 0 end) as pedidos_90d
        from gold.fct_pedidos
        where data_pedido <= date '{corte}'
        group by cliente_id
        order by cliente_id
        """
    )


FEATURES = ["recencia_dias", "frequencia", "valor_total", "ticket_medio", "categorias", "pct_app",
            "dias_de_casa", "pedidos_90d"]


def prever_churn(ws: Workspace, janela_dias: int = 90) -> dict:
    """Treina um modelo de churn (cliente que não compra nos próximos `janela_dias`) com dados
    do passado, valida com AUC e aplica na base atual para estimar a receita em risco."""
    corte_treino = (ws.data_corte - timedelta(days=janela_dias)).isoformat()
    base = _features(ws, corte_treino)
    compraram = ws.df(
        f"select distinct cliente_id from gold.fct_pedidos "
        f"where data_pedido > date '{corte_treino}' and data_pedido <= date '{ws.data_corte}'"
    )["cliente_id"]
    base["churn"] = (~base["cliente_id"].isin(compraram)).astype(int)

    x_tr, x_te, y_tr, y_te = train_test_split(
        base[FEATURES].astype(float), base["churn"], test_size=0.25, random_state=7, stratify=base["churn"]
    )
    modelo = GradientBoostingClassifier(random_state=7, n_estimators=150, max_depth=3, learning_rate=0.05)
    modelo.fit(x_tr, y_tr)
    auc = float(roc_auc_score(y_te, modelo.predict_proba(x_te)[:, 1]))

    atual = _features(ws, ws.data_corte.isoformat())
    atual = atual[atual["recencia_dias"] <= 365].copy()  # clientes ativos no último ano
    atual["prob_churn"] = modelo.predict_proba(atual[FEATURES].astype(float))[:, 1]
    atual["risco"] = pd.cut(atual["prob_churn"], [-0.01, 0.35, 0.6, 1.0], labels=["baixo", "médio", "alto"])
    ws.con.register("score_df", atual[["cliente_id", "prob_churn", "risco", "valor_total", "recencia_dias"]])
    ws.con.execute("create or replace table gold.score_churn as select * from score_df")
    ws.con.unregister("score_df")

    receita_12m = ws.df(
        f"select cliente_id, sum(valor_liquido) as receita_12m from gold.fct_pedidos "
        f"where data_pedido > date '{ws.data_corte}' - interval 365 day group by 1"
    )
    atual = atual.merge(receita_12m, on="cliente_id", how="left").fillna({"receita_12m": 0})
    seg = (
        atual.groupby("risco", observed=False)
        .agg(clientes=("cliente_id", "count"), receita_12m=("receita_12m", "sum"),
             prob_media=("prob_churn", "mean"))
        .reset_index()
    )
    ws.registrar(Artefato("cientista", "tabela", "Clientes ativos por faixa de risco de churn",
                          para_markdown(seg)))

    imp = (
        pd.DataFrame({"variavel": FEATURES, "importancia": modelo.feature_importances_})
        .sort_values("importancia", ascending=False)
        .head(4)
    )
    ws.registrar(Artefato("cientista", "tabela", "O que mais explica o churn (importância no modelo)",
                          para_markdown(imp)))

    alto = seg[seg["risco"] == "alto"]
    resultado = {
        "modelo": "Gradient Boosting (scikit-learn)",
        "auc_teste": round(auc, 3),
        "taxa_churn_historica_pct": round(float(base["churn"].mean() * 100), 1),
        "clientes_ativos_avaliados": int(len(atual)),
        "clientes_risco_alto": int(alto["clientes"].sum()),
        "receita_12m_em_risco": round(float(alto["receita_12m"].sum()), 2),
    }
    ws.registrar(Artefato("cientista", "metricas", "Modelo de churn", resultado))
    return resultado
