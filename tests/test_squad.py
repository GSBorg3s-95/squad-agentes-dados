from squad import agentes
from squad.agentes import Plano, Tarefa, planejar, planejar_regras
from squad.cli import rodar
from squad.ferramentas import engenharia

DEMANDA = ("Como estão as vendas por mês e por categoria? Quero a previsão dos próximos 2 meses "
           "e os clientes em risco de churn.")


def _agentes(plano: Plano) -> list[str]:
    return [t.agente for t in plano.tarefas]


def test_plano_por_regras_distribui_para_o_time_certo():
    assert _agentes(planejar_regras(DEMANDA, gold_pronta=False)) == ["engenheiro", "analista", "cientista"]
    assert _agentes(planejar_regras("Qual o ticket médio por UF?", gold_pronta=False)) == ["engenheiro", "analista"]
    assert _agentes(planejar_regras("Quais clientes têm risco de churn?", gold_pronta=True)) == ["cientista"]
    assert "2 meses" in planejar_regras(DEMANDA, gold_pronta=True).tarefas[-1].objetivo


class _ModeloFalso:
    """Simula um LLM que esqueceu o engenheiro no plano."""

    def with_structured_output(self, _schema):
        return self

    def invoke(self, _mensagens):
        return Plano(entendimento="x", tarefas=[Tarefa(agente="analista", objetivo="KPIs")])


def test_guardrail_coloca_engenheiro_antes_quando_llm_esquece(ws):
    assert _agentes(planejar("KPIs", ws, _ModeloFalso())) == ["engenheiro", "analista"]


def test_squad_completo_de_ponta_a_ponta(tmp_path, pasta_dados):
    estado = rodar(DEMANDA, tmp_path / "run", pasta_dados, mostrar=False)
    assert [t["status"] for t in estado["tarefas"]] == ["ok", "ok", "ok"]
    quem = [h.split(":")[0] for h in estado["historico"]]
    assert quem == ["tech_lead", "engenheiro", "tech_lead", "analista", "tech_lead", "cientista",
                    "tech_lead", "apresentador"]
    relatorio = (tmp_path / "run" / "relatorio.md").read_text()
    for trecho in ("Resumo executivo", "Receita por categoria", "Previsão de receita: próximos 2 meses",
                   "risco de churn", "graficos/previsao-receita.png"):
        assert trecho in relatorio
    assert (tmp_path / "run" / "artefatos.json").exists()


def test_tech_lead_pede_para_refazer_quando_da_erro(tmp_path, pasta_dados, monkeypatch):
    original = agentes.ROTEIROS["analista"]
    chamadas = {"n": 0}

    def instavel(ws, objetivo):
        chamadas["n"] += 1
        if chamadas["n"] == 1:
            raise TimeoutError("warehouse ocupado")
        return original(ws, objetivo)

    monkeypatch.setitem(agentes.ROTEIROS, "analista", instavel)
    estado = rodar("receita por categoria", tmp_path / "run", pasta_dados, mostrar=False)
    analista = next(t for t in estado["tarefas"] if t["agente"] == "analista")
    assert analista["status"] == "ok" and analista["tentativas"] == 2
    assert any("pedi para refazer para analista" in h for h in estado["historico"])


def test_sem_base_o_resto_do_plano_e_cancelado(tmp_path, pasta_dados, monkeypatch):
    def quebra(_ws):
        raise FileNotFoundError("arquivo bruto sumiu")

    monkeypatch.setattr(engenharia, "ingerir_bronze", quebra)
    estado = rodar(DEMANDA, tmp_path / "run", pasta_dados, mostrar=False)
    assert [t["status"] for t in estado["tarefas"]] == ["falhou", "cancelada", "cancelada"]
    assert (tmp_path / "run" / "relatorio.md").exists()


def test_modo_llm_especialista_chama_ferramentas_de_verdade(ws):
    """Simula as respostas do LLM para validar a ligação create_agent + tools sem gastar API."""
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage

    class ModeloComTools(GenericFakeChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    roteiro = [AIMessage("", tool_calls=[{"name": nome, "args": {}, "id": f"c{i}"}])
               for i, nome in enumerate(["ingerir_bronze", "tratar_silver", "checar_qualidade", "modelar_gold"])]
    roteiro.append(AIMessage("Base pronta e 7/7 testes de qualidade aprovados."))
    modelo = ModeloComTools(messages=iter(roteiro))

    resumo = agentes.executar_especialista("engenheiro", "Preparar a base", "KPIs", "", ws, modelo)
    assert resumo.startswith("Base pronta")
    assert ws.tabela_existe("gold.fct_pedidos")
    assert len(ws.do_agente("engenheiro")) == 4
