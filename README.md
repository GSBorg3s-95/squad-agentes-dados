# 🤖 Squad de Dados Multiagente com LangGraph

Um **time de dados feito de agentes de IA**. A demanda do negócio entra em linguagem natural, um
agente **Tech Lead** entende e distribui o trabalho para um **Engenheiro**, um **Analista** e um
**Cientista de Dados**. Cada um usa ferramentas reais (DuckDB, SQL, scikit-learn), o Tech Lead revisa
o que volta e um **Apresentador** entrega o relatório final com números, gráficos e o SQL usado.

```text
"Quero entender como estão as vendas: receita por mês e por categoria,
 previsão para os próximos 3 meses e quais clientes estão em risco de churn."
```

```text
🧭 tech_lead: entendi a demanda e montei o plano (engenheiro → analista → cientista → apresentador)
🛠️  engenheiro: Carreguei 45.935 pedidos e 4.000 clientes na bronze. Na silver removi 544 duplicatas e mandei
    37 pedidos para quarentena. Qualidade: 7/7 testes aprovados. Gold pronta com 2 tabelas.
📊 analista: receita dos últimos 12 meses de R$ 5.643.773 (+40,0% sobre os 12 anteriores); ticket médio de
    R$ 267,11 e 3.057 clientes ativos; Eletrônicos lidera com 53% da receita.
🧪 cientista: Previsão de R$ 1.726.199 para os próximos 3 meses (erro médio de 7,2% no backtest); 761 clientes
    com risco alto de churn e R$ 593.756 de receita anual em risco (AUC 0,82).
🎤 apresentador: relatório pronto em relatorio.md
```

👉 Veja o **[relatório gerado nessa execução](docs/exemplo/relatorio.md)**.

## Arquitetura: padrão supervisor no LangGraph

```mermaid
flowchart TD
    D([Demanda do negócio]) --> TL{{🧭 Tech Lead<br/>planeja, delega e revisa}}
    TL -- tarefa --> ENG[🛠️ Engenheiro<br/>bronze → silver → gold<br/>testes de qualidade]
    TL -- tarefa --> ANA[📊 Analista<br/>SQL somente leitura<br/>KPIs e gráficos]
    TL -- tarefa --> CIE[🧪 Cientista<br/>previsão de receita<br/>modelo de churn]
    ENG -- resultado --> TL
    ANA -- resultado --> TL
    CIE -- resultado --> TL
    TL -- plano concluído --> APR[🎤 Apresentador<br/>relatório executivo]
    APR --> R([relatorio.md + gráficos + artefatos.json])
    ENG & ANA & CIE <-.-> DB[(DuckDB<br/>workspace do squad)]
```

| Agente | Responsabilidade | Ferramentas |
|---|---|---|
| 🧭 **Tech Lead** (supervisor) | Transforma a demanda em um plano estruturado (Pydantic), delega uma tarefa por vez, refaz quem falhou e cancela o resto se a base não ficar pronta | `with_structured_output(Plano)` |
| 🛠️ **Engenheiro** | Carga bronze com linhagem, deduplicação, quarentena de inválidos, 7 testes de qualidade, modelagem gold | `ingerir_bronze`, `tratar_silver`, `checar_qualidade`, `modelar_gold` |
| 📊 **Analista** | KPIs, cortes por mês, categoria, UF e canal, gráficos. Só consegue rodar `SELECT` | `descrever_tabelas`, `executar_sql`, `gerar_grafico` |
| 🧪 **Cientista** | Previsão de receita com backtest (MAPE) e modelo de churn com validação (AUC) | `prever_receita`, `prever_churn` |
| 🎤 **Apresentador** | Resumo executivo, linha do tempo do squad, tabelas, gráficos e SQL de cada resultado | LLM + template |

## Destaques técnicos

- **LangGraph 1.x no padrão supervisor**: roteamento com `Command(goto=...)`, estado tipado com reducer
  para o histórico, `context_schema` para injetar o workspace e o modelo, `InMemorySaver` como checkpointer
  e streaming dos passos no terminal.
- **Especialistas são agentes ReAct** (`langchain.agents.create_agent`) com tools próprias: cada um só
  enxerga as ferramentas do seu papel.
- **Guardrails**: o analista não consegue alterar dados (validação de SQL somente leitura); o Tech Lead
  coloca o engenheiro na frente se o LLM esquecer; tarefas com erro são refeitas até 2 vezes; se a base
  falhar, as tarefas dependentes são canceladas em vez de produzir números errados.
- **Dois modos de execução**: com `ANTHROPIC_API_KEY` os agentes usam Claude para planejar e decidir quais
  ferramentas chamar; sem chave, um **modo demonstração** segue um roteiro fixo com as mesmas ferramentas.
  Qualquer pessoa roda o projeto em segundos, e os testes são determinísticos.
- **Ciência de dados de verdade**: regressão com tendência e efeito Black Friday/Natal validada por backtest;
  churn com Gradient Boosting treinado com corte temporal (sem vazamento de futuro) e receita em risco.
- **Dados sintéticos com problemas reais** injetados de propósito: duplicatas, valores negativos, datas
  no futuro, categoria nula e UF em minúsculas.
- **15 testes** (pytest): ferramentas, idempotência, bloqueio de SQL destrutivo, plano do Tech Lead,
  guardrail com LLM simulado, squad de ponta a ponta, retry e cancelamento, e o modo LLM com um modelo
  falso que faz tool calls de verdade.

## Como rodar

```bash
git clone https://github.com/GSBorg3s-95/squad-agentes-dados.git
cd squad-agentes-dados
python -m venv .venv && source .venv/bin/activate
make install

make demo                       # modo demonstração, sem chave
make test                       # 15 testes

export ANTHROPIC_API_KEY=...    # modo LLM: Claude planeja e escolhe as ferramentas
squad "Qual UF mais cresceu em receita e qual o ticket médio por canal?"
```

Variáveis opcionais: `SQUAD_MODELO` (padrão `claude-sonnet-5-5`). Use `--offline` para forçar o modo
demonstração e `make grafo` para imprimir o grafo compilado em Mermaid.

## Estrutura

```text
src/squad/
├── grafo.py            # StateGraph: Tech Lead (supervisor) + especialistas + Apresentador
├── agentes.py          # prompts, plano estruturado, guardrails, agentes ReAct e roteiros do modo demo
├── relatorio.py        # Apresentador: relatório Markdown
├── workspace.py        # DuckDB, artefatos e formatação
├── dados.py            # gerador da base sintética (loja online, 24 meses)
├── cli.py              # linha de comando com streaming dos passos
└── ferramentas/
    ├── engenharia.py   # bronze, silver, qualidade, gold
    ├── analise.py      # SQL somente leitura e gráficos
    └── ciencia.py      # previsão de receita e churn
```

## Próximos passos

- Human-in-the-loop: pausar com `interrupt()` para o gestor aprovar o plano antes da execução.
- Avaliação dos agentes com LangSmith ou MLflow (qualidade do SQL e do resumo).
- Rodar as mesmas ferramentas em Databricks (Unity Catalog + SQL Warehouse) no lugar do DuckDB.

---

Feito por **Gabriel Borges**, engenheiro de dados ·
[LinkedIn](https://www.linkedin.com/in/gabrielsborges-dados) · [GitHub](https://github.com/GSBorg3s-95)

Todos os dados são fictícios, gerados por `src/squad/dados.py`.
