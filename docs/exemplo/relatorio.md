# Relatório do Squad de Dados

> **Demanda:** Quero entender como estão as vendas da loja: receita por mês e por categoria, previsão para os próximos 3 meses e quais clientes estão em risco de churn.

**Entendimento do Tech Lead:** Plano por regras (modo demonstração): preparar e validar a base, medir receita e KPIs, modelar previsão e/ou risco de churn.

_Modo: demonstração, sem LLM · Dados até 30/11/2026_

## Resumo executivo

- **Engenheiro:** Carreguei 45.935 pedidos e 4.000 clientes na bronze. Na silver removi 544 duplicatas e mandei 37 pedidos para quarentena. Qualidade: 7/7 testes aprovados. Gold pronta com 2 tabelas.
- **Analista:** Principais números: receita dos últimos 12 meses de R$ 5.643.773 (+40,0% sobre os 12 anteriores); ticket médio de R$ 267,11 e 3.057 clientes ativos; Eletrônicos lidera com 53% da receita.
- **Cientista:** Previsão de R$ 1.726.199 para os próximos 3 meses (erro médio de 7,2% no backtest); 761 clientes com risco alto de churn e R$ 593.756 de receita anual em risco (AUC 0,82).

## Como o squad trabalhou

| # | agente | tarefa delegada pelo Tech Lead | status | tentativas |
|---|---|---|---|---|
| 1 | engenheiro | Preparar a base: carga bronze, tratamento e qualidade na silver, gold | ok | 1 |
| 2 | analista | KPIs de vendas dos últimos 12 meses e receita por mês, categoria, com gráficos | ok | 1 |
| 3 | cientista | Prever a receita dos próximos 3 meses e estimar o risco de churn e a receita em risco | ok | 1 |
| 4 | apresentador | Consolidar o relatório | ok | 1 |

## 🛠️ Engenharia de dados

### Carga na camada bronze

- **clientes:** 4.000
- **pedidos:** 45.935

### Tratamento na camada silver

- **pedidos_bronze:** 45.935
- **duplicatas_removidas:** 544
- **pedidos_silver:** 45.354
- **uf_padronizadas:** 60
- **categoria_nula_tratada:** 40
- **quarentena:** data_futura_ou_invalida: 12, valor_invalido: 25

### Testes de qualidade de dados

- **aprovados:** 7
- **total:** 7
- **falhas:** nenhuma

### Tabelas gold disponíveis

| tabela              |   linhas |
|:--------------------|---------:|
| gold.fct_pedidos    |   36.396 |
| gold.vendas_mensais |    4.846 |


## 📊 Análise

### Indicadores dos últimos 12 meses

- **receita_12m:** 5.643.772,58
- **receita_12m_anterior:** 4.031.289,15
- **crescimento_pct:** 40
- **pedidos_12m:** 21.129
- **ticket_medio_12m:** 267,11
- **clientes_ativos_12m:** 3.057

<details><summary>SQL</summary>

```sql
with base as (
  select *, data_pedido > date '2026-11-30' - interval 365 day as ult_12m,
            data_pedido > date '2026-11-30' - interval 730 day
              and data_pedido <= date '2026-11-30' - interval 365 day as ant_12m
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
```

</details>

### Receita líquida por mês (R$)

![Receita líquida por mês (R$)](graficos/receita-liquida-por-mes-r.png)

<details><summary>SQL</summary>

```sql
select mes, sum(valor_liquido) as receita from gold.fct_pedidos group by 1 order by 1
```

</details>

### Receita por categoria (últimos 12 meses)

| categoria     |      receita |   pedidos |   ticket_medio |   participacao_pct |
|:--------------|-------------:|----------:|---------------:|-------------------:|
| Eletrônicos   | 2.984.175,52 |     3.849 |         775,31 |              52,88 |
| Casa          |   925.296,96 |     4.644 |         199,25 |              16,40 |
| Moda          |   806.480,94 |     5.289 |         152,48 |              14,29 |
| Esporte       |   503.350,22 |     2.190 |         229,84 |               8,92 |
| Beleza        |   320.233,95 |     3.509 |          91,26 |               5,67 |
| Livros        |   100.491,02 |     1.630 |          61,65 |               1,78 |
| Não informada |     3.743,97 |        18 |         208,00 |               0,07 |

<details><summary>SQL</summary>

```sql
select categoria, sum(valor_liquido) as receita, count(*) as pedidos, avg(valor_liquido) as ticket_medio, 100 * sum(valor_liquido) / sum(sum(valor_liquido)) over () as participacao_pct from gold.fct_pedidos where data_pedido > date '2026-11-30' - interval 365 day group by 1 order by receita desc
```

</details>

### Receita por categoria, últimos 12 meses (R$)

![Receita por categoria, últimos 12 meses (R$)](graficos/receita-por-categoria-ultimos-12-meses-r.png)

<details><summary>SQL</summary>

```sql
select categoria, sum(valor_liquido) as receita, count(*) as pedidos, avg(valor_liquido) as ticket_medio, 100 * sum(valor_liquido) / sum(sum(valor_liquido)) over () as participacao_pct from gold.fct_pedidos where data_pedido > date '2026-11-30' - interval 365 day group by 1 order by receita desc
```

</details>


## 🧪 Ciência de dados

### Previsão de receita: próximos 3 meses

| mes     |   receita_prevista |   limite_inferior |   limite_superior |
|:--------|-------------------:|------------------:|------------------:|
| 2026-12 |            642.585 |           597.073 |           688.098 |
| 2027-01 |            536.137 |           490.625 |           581.649 |
| 2027-02 |            547.477 |           501.965 |           592.989 |

### Receita mensal: real e previsão

![Receita mensal: real e previsão](graficos/previsao-receita.png)

### Qualidade do modelo de previsão

- **modelo:** Regressão linear: tendência + efeito Black Friday/Natal
- **erro médio no backtest (MAPE):** 7,2%

### Clientes ativos por faixa de risco de churn

| risco   |   clientes |   receita_12m |   prob_media |
|:--------|-----------:|--------------:|-------------:|
| baixo   |      1.527 |  4.376.086,05 |         0,17 |
| médio   |        770 |    673.930,99 |         0,48 |
| alto    |        761 |    593.755,54 |         0,77 |

### O que mais explica o churn (importância no modelo)

| variavel      |   importancia |
|:--------------|--------------:|
| recencia_dias |          0,65 |
| valor_total   |          0,10 |
| frequencia    |          0,07 |
| pedidos_90d   |          0,06 |

### Modelo de churn

- **modelo:** Gradient Boosting (scikit-learn)
- **auc_teste:** 0,82
- **taxa_churn_historica_pct:** 44,80
- **clientes_ativos_avaliados:** 3.058
- **clientes_risco_alto:** 761
- **receita_12m_em_risco:** 593.755,54
