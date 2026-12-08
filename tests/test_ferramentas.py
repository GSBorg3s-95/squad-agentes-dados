import pandas as pd
import pytest

from squad.dados import gerar
from squad.ferramentas import analise, ciencia, engenharia


def test_dados_sao_deterministicos_e_tem_sujeira(tmp_path, pasta_dados):
    gerar(tmp_path, n_clientes=1200)
    a = pd.read_csv(pasta_dados / "pedidos.csv")
    b = pd.read_csv(tmp_path / "pedidos.csv")
    pd.testing.assert_frame_equal(a, b)
    assert a["pedido_id"].duplicated().sum() > 0
    assert (a["valor_bruto"] < 0).sum() == 25
    assert a["categoria"].isna().sum() == 40


def test_engenharia_trata_e_passa_na_qualidade(ws):
    carga = engenharia.ingerir_bronze(ws)
    silver = engenharia.tratar_silver(ws)
    assert silver["pedidos_silver"] == carga["pedidos"] - silver["duplicatas_removidas"] - sum(
        silver["quarentena"].values()
    )
    assert silver["quarentena"] == {"data_futura_ou_invalida": 12, "valor_invalido": 25}
    assert silver["uf_padronizadas"] == 60
    dq = engenharia.checar_qualidade(ws)
    assert dq["aprovados"] == dq["total"] and not dq["falhas"]
    gold = engenharia.modelar_gold(ws)
    assert set(gold) == {"gold.fct_pedidos", "gold.vendas_mensais"}


def test_engenharia_e_idempotente(ws):
    for _ in range(2):
        engenharia.ingerir_bronze(ws)
        engenharia.tratar_silver(ws)
        engenharia.modelar_gold(ws)
    n, distintos = ws.con.execute("select count(*), count(distinct pedido_id) from gold.fct_pedidos").fetchone()
    assert n == distintos


@pytest.mark.parametrize("sql", [
    "drop table gold.fct_pedidos",
    "select 1; delete from gold.fct_pedidos",
    "with x as (select 1) insert into t select * from x",
    "copy gold.fct_pedidos to 'vazou.csv'",
])
def test_analista_nao_altera_dados(sql):
    with pytest.raises(ValueError):
        analise.validar_sql(sql)


def test_analista_sql_e_grafico(ws):
    engenharia.ingerir_bronze(ws)
    engenharia.tratar_silver(ws)
    engenharia.modelar_gold(ws)
    md = analise.executar_sql(ws, "select categoria, count(*) n from gold.fct_pedidos group by 1", "teste")
    assert "categoria" in md
    analise.grafico(ws, "select mes, sum(valor_liquido) r from gold.fct_pedidos group by 1 order by 1",
                    "mes", "r", "Receita por mês")
    assert (ws.pasta / "graficos" / "receita-por-mes.png").exists()
    assert [a.tipo for a in ws.do_agente("analista")][-2:] == ["tabela", "grafico"]


def test_cientista_previsao_e_churn(ws):
    engenharia.ingerir_bronze(ws)
    engenharia.tratar_silver(ws)
    engenharia.modelar_gold(ws)
    prev = ciencia.prever_receita(ws, meses=4)
    assert list(prev["previsao"]) == ["2026-12", "2027-01", "2027-02", "2027-03"]
    assert all(v > 0 for v in prev["previsao"].values())
    assert prev["mape_backtest_3m_pct"] < 25
    churn = ciencia.prever_churn(ws)
    assert churn["auc_teste"] > 0.65  # melhor que o acaso com folga
    assert ws.tabela_existe("gold.score_churn")
