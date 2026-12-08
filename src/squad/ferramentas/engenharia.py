"""Ferramentas do Agente Engenheiro de Dados: bronze -> silver -> gold no DuckDB."""

from __future__ import annotations

from squad.workspace import Artefato, Workspace, para_markdown


def ingerir_bronze(ws: Workspace) -> dict:
    """Carrega os CSVs brutos na camada bronze, com colunas de linhagem."""
    ws.con.execute("create schema if not exists bronze")
    contagens = {}
    for tabela in ("clientes", "pedidos"):
        arquivo = ws.pasta_dados / f"{tabela}.csv"
        if not arquivo.exists():
            raise FileNotFoundError(f"Arquivo bruto não encontrado: {arquivo}. Rode `make dados`.")
        ws.con.execute(
            f"""
            create or replace table bronze.{tabela} as
            select *, '{arquivo.name}' as _arquivo, current_timestamp as _carregado_em
            from read_csv('{arquivo.as_posix()}', header = true, all_varchar = true)
            """
        )
        contagens[tabela] = ws.con.execute(f"select count(*) from bronze.{tabela}").fetchone()[0]
    ws.registrar(Artefato("engenheiro", "metricas", "Carga na camada bronze", contagens))
    return contagens


def tratar_silver(ws: Workspace) -> dict:
    """Tipagem, padronização, deduplicação e quarentena de registros inválidos."""
    ws.con.execute("create schema if not exists silver")
    corte = ws.data_corte.isoformat()
    ws.con.execute(
        """
        create or replace table silver.clientes as
        select cliente_id,
               cast(data_cadastro as date) as data_cadastro,
               upper(trim(uf)) as uf,
               lower(trim(canal_aquisicao)) as canal_aquisicao
        from bronze.clientes
        qualify row_number() over (partition by cliente_id order by data_cadastro) = 1
        """
    )
    ws.con.execute(
        f"""
        create or replace temp view pedidos_tipados as
        select pedido_id,
               cliente_id,
               try_cast(data_pedido as date) as data_pedido,
               coalesce(nullif(trim(categoria), ''), 'Não informada') as categoria,
               lower(trim(canal)) as canal,
               try_cast(valor_bruto as decimal(12, 2)) as valor_bruto,
               coalesce(try_cast(desconto as decimal(12, 2)), 0) as desconto,
               lower(trim(status)) as status,
               case
                 when try_cast(valor_bruto as decimal(12, 2)) is null
                   or try_cast(valor_bruto as decimal(12, 2)) <= 0 then 'valor_invalido'
                 when try_cast(data_pedido as date) is null
                   or try_cast(data_pedido as date) > date '{corte}' then 'data_futura_ou_invalida'
                 when cliente_id not in (select cliente_id from silver.clientes) then 'cliente_inexistente'
               end as motivo_quarentena
        from bronze.pedidos
        qualify row_number() over (partition by pedido_id order by _carregado_em) = 1
        """
    )
    ws.con.execute(
        "create or replace table silver.pedidos as "
        "select * exclude (motivo_quarentena) from pedidos_tipados where motivo_quarentena is null"
    )
    ws.con.execute(
        "create or replace table silver.quarentena_pedidos as "
        "select * from pedidos_tipados where motivo_quarentena is not null"
    )

    q = ws.con.execute
    relatorio = {
        "pedidos_bronze": q("select count(*) from bronze.pedidos").fetchone()[0],
        "duplicatas_removidas": q(
            "select count(*) - count(distinct pedido_id) from bronze.pedidos"
        ).fetchone()[0],
        "pedidos_silver": q("select count(*) from silver.pedidos").fetchone()[0],
        "uf_padronizadas": q(
            "select count(*) from bronze.clientes where uf <> upper(trim(uf))"
        ).fetchone()[0],
        "categoria_nula_tratada": q(
            "select count(*) from silver.pedidos where categoria = 'Não informada'"
        ).fetchone()[0],
    }
    motivos = q(
        "select motivo_quarentena, count(*) from silver.quarentena_pedidos group by 1 order by 1"
    ).fetchall()
    relatorio["quarentena"] = {m: n for m, n in motivos}
    ws.registrar(Artefato("engenheiro", "metricas", "Tratamento na camada silver", relatorio))
    return relatorio


def checar_qualidade(ws: Workspace) -> dict:
    """Testes de qualidade de dados na silver. Cada teste conta as linhas que violam a regra."""
    testes = {
        "pedido_id único": "select count(*) - count(distinct pedido_id) from silver.pedidos",
        "valor_bruto > 0": "select count(*) from silver.pedidos where valor_bruto <= 0",
        "desconto <= valor_bruto": "select count(*) from silver.pedidos where desconto > valor_bruto",
        "data dentro do período": (
            f"select count(*) from silver.pedidos where data_pedido > date '{ws.data_corte}'"
        ),
        "cliente existe (FK)": (
            "select count(*) from silver.pedidos p "
            "left join silver.clientes c using (cliente_id) where c.cliente_id is null"
        ),
        "status válido": (
            "select count(*) from silver.pedidos where status not in ('entregue', 'cancelado')"
        ),
        "UF com 2 letras maiúsculas": (
            "select count(*) from silver.clientes where not regexp_matches(uf, '^[A-Z]{2}$')"
        ),
    }
    resultado = {nome: ws.con.execute(sql).fetchone()[0] for nome, sql in testes.items()}
    aprovados = sum(1 for v in resultado.values() if v == 0)
    resumo = {"aprovados": aprovados, "total": len(testes), "falhas": {k: v for k, v in resultado.items() if v}}
    ws.registrar(Artefato("engenheiro", "metricas", "Testes de qualidade de dados", resumo))
    return resumo


def modelar_gold(ws: Workspace) -> dict:
    """Cria as tabelas de consumo usadas pelo Analista e pelo Cientista."""
    ws.con.execute("create schema if not exists gold")
    ws.con.execute(
        """
        create or replace table gold.fct_pedidos as
        select p.pedido_id, p.cliente_id, p.data_pedido,
               date_trunc('month', p.data_pedido)::date as mes,
               p.categoria, p.canal, c.uf,
               p.valor_bruto, p.desconto,
               p.valor_bruto - p.desconto as valor_liquido
        from silver.pedidos p
        join silver.clientes c using (cliente_id)
        where p.status = 'entregue'
        """
    )
    ws.con.execute(
        """
        create or replace table gold.vendas_mensais as
        select mes, categoria, uf, canal,
               count(*) as pedidos,
               count(distinct cliente_id) as clientes,
               sum(valor_liquido) as receita
        from gold.fct_pedidos
        group by all
        """
    )
    info = ws.df(
        """
        select schema_name || '.' || table_name as tabela, estimated_size as linhas
        from duckdb_tables() where schema_name = 'gold' order by 1
        """
    )
    ws.registrar(Artefato("engenheiro", "tabela", "Tabelas gold disponíveis", para_markdown(info)))
    return dict(zip(info["tabela"], info["linhas"], strict=True))
