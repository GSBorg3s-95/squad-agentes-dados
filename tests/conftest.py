from datetime import date
from pathlib import Path

import pytest

from squad.dados import gerar
from squad.workspace import Workspace


@pytest.fixture(scope="session")
def pasta_dados(tmp_path_factory) -> Path:
    destino = tmp_path_factory.mktemp("raw")
    gerar(destino, n_clientes=1200)
    return destino


@pytest.fixture
def ws(tmp_path, pasta_dados):
    w = Workspace(pasta=tmp_path / "saida", pasta_dados=pasta_dados, data_corte=date(2026, 11, 30))
    yield w
    w.fechar()
