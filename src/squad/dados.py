"""Gera a base sintética de uma loja online fictícia (24 meses de pedidos).

Os dados são 100% inventados e determinísticos (semente fixa). Problemas reais foram
injetados de propósito para o Agente Engenheiro tratar: pedidos duplicados, valores
negativos, datas no futuro, UF em caixa baixa e categoria nula.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

UFS = ["SP", "RJ", "MG", "PR", "RS", "SC", "BA", "PE", "GO", "DF", "CE", "ES"]
PESO_UF = [0.34, 0.13, 0.11, 0.07, 0.07, 0.05, 0.05, 0.04, 0.04, 0.04, 0.03, 0.03]
CATEGORIAS = {
    # categoria: (ticket médio, desvio, peso)
    "Eletrônicos": (820.0, 380.0, 0.18),
    "Casa": (210.0, 90.0, 0.22),
    "Moda": (160.0, 70.0, 0.25),
    "Beleza": (95.0, 40.0, 0.17),
    "Esporte": (240.0, 110.0, 0.10),
    "Livros": (65.0, 25.0, 0.08),
}
CANAIS = ["app", "site", "marketplace"]
PESO_CANAL = [0.48, 0.32, 0.20]

DATA_INICIO = pd.Timestamp("2024-12-01")
DATA_FIM = pd.Timestamp("2026-11-30")


def gerar(destino: Path, n_clientes: int = 4000, semente: int = 42) -> dict[str, int]:
    rng = np.random.default_rng(semente)
    destino.mkdir(parents=True, exist_ok=True)

    # ---------- clientes ----------
    ids = [f"CL{i:05d}" for i in range(1, n_clientes + 1)]
    dias_total = (DATA_FIM - DATA_INICIO).days
    # 55% já eram clientes antes do início do período; o resto entra ao longo dos 24 meses
    antigos = rng.uniform(0, 1, n_clientes) < 0.55
    offset = np.where(antigos, -rng.integers(30, 900, n_clientes), rng.integers(0, dias_total - 30, n_clientes))
    cadastro = DATA_INICIO + pd.to_timedelta(offset, unit="D")
    clientes = pd.DataFrame(
        {
            "cliente_id": ids,
            "data_cadastro": cadastro.date,
            "uf": rng.choice(UFS, n_clientes, p=PESO_UF),
            "canal_aquisicao": rng.choice(CANAIS, n_clientes, p=PESO_CANAL),
        }
    )
    # perfil de compra: frequência (pedidos/mês) e propensão a parar de comprar
    freq = rng.gamma(shape=1.4, scale=0.55, size=n_clientes)
    abandono = rng.uniform(0, 1, n_clientes) < 0.30  # 30% param de comprar em algum momento

    # ---------- pedidos ----------
    cats = list(CATEGORIAS)
    peso_cat = np.array([c[2] for c in CATEGORIAS.values()])
    peso_cat = peso_cat / peso_cat.sum()
    linhas = []
    pid = 0
    for i, cid in enumerate(ids):
        inicio = max(pd.Timestamp(cadastro[i]), DATA_INICIO)
        fim = DATA_FIM
        if abandono[i]:
            fim = inicio + pd.Timedelta(days=int(rng.integers(30, max(31, (DATA_FIM - inicio).days))))
            fim = min(fim, DATA_FIM)
        meses = max((fim - inicio).days / 30.4, 0.5)
        n = rng.poisson(freq[i] * meses)
        if n == 0:
            continue
        dias = rng.integers(0, max(1, (fim - inicio).days), n)
        for d in dias:
            data = inicio + pd.Timedelta(days=int(d))
            # sazonalidade: Black Friday (nov) e Natal (dez) geram pedidos extras
            repeticoes = 2 if data.month in (11, 12) and rng.uniform() < 0.35 else 1
            for _ in range(repeticoes):
                cat = rng.choice(cats, p=peso_cat)
                media, desvio, _ = CATEGORIAS[cat]
                valor = max(15.0, rng.normal(media, desvio))
                pid += 1
                linhas.append(
                    {
                        "pedido_id": f"PD{pid:07d}",
                        "cliente_id": cid,
                        "data_pedido": data.date(),
                        "categoria": cat,
                        "canal": rng.choice(CANAIS, p=PESO_CANAL),
                        "valor_bruto": round(valor, 2),
                        "desconto": round(valor * rng.choice([0, 0, 0, 0.05, 0.10, 0.15]), 2),
                        "status": rng.choice(["entregue"] * 4 + ["cancelado"]),
                    }
                )
    pedidos = pd.DataFrame(linhas)

    # crescimento da loja ao longo do tempo: descarta parte dos pedidos antigos
    idade = (DATA_FIM - pd.to_datetime(pedidos["data_pedido"])).dt.days / dias_total
    manter = rng.uniform(0, 1, len(pedidos)) > idade * 0.35
    pedidos = pedidos[manter].sort_values(["data_pedido", "pedido_id"]).reset_index(drop=True)

    # ---------- sujeira injetada ----------
    n_dup = int(len(pedidos) * 0.012)
    dup = pedidos.sample(n_dup, random_state=semente)
    idx_neg = pedidos.sample(25, random_state=semente + 1).index
    pedidos.loc[idx_neg, "valor_bruto"] = -pedidos.loc[idx_neg, "valor_bruto"]
    idx_fut = pedidos.sample(12, random_state=semente + 2).index
    pedidos.loc[idx_fut, "data_pedido"] = pd.Timestamp("2027-03-15").date()
    idx_cat = pedidos.sample(40, random_state=semente + 3).index
    pedidos.loc[idx_cat, "categoria"] = None
    idx_uf = clientes.sample(60, random_state=semente).index
    clientes.loc[idx_uf, "uf"] = clientes.loc[idx_uf, "uf"].str.lower()
    pedidos = pd.concat([pedidos, dup]).sample(frac=1, random_state=semente).reset_index(drop=True)

    clientes.to_csv(destino / "clientes.csv", index=False)
    pedidos.to_csv(destino / "pedidos.csv", index=False)
    return {"clientes": len(clientes), "pedidos": len(pedidos)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--destino", default="data/raw")
    args = p.parse_args()
    print(gerar(Path(args.destino)))


if __name__ == "__main__":
    main()
