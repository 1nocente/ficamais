"""Testes de carregamento de artefatos do dashboard."""

from __future__ import annotations

import pytest

from ficamais.app_dados import (
    carregar_json_artefato,
    obter_desenho_ab,
    obter_tabela_politicas,
)


def test_artefato_inexistente_retorna_vazio():
    assert carregar_json_artefato("nao_existe.json") == {}


def test_tabela_politicas_vazia_sem_fase5():
    assert obter_tabela_politicas({}).empty
    assert obter_desenho_ab({}).empty


def test_tabela_politicas_converte_percentuais():
    fase5 = {
        "cenario_central": {
            "politicas": [
                {
                    "politica": "valor_esperado_top1pct",
                    "n_ofertados": 566,
                    "lucro_incremental_esperado": -77.81,
                    "roi_cupom": -0.19,
                    "uplift_minimo_viavel": 0.3277,
                }
            ]
        }
    }
    df = obter_tabela_politicas(fase5)
    assert len(df) == 1
    assert df["Uplift Mínimo Viável"].iloc[0] == pytest.approx(32.77)
