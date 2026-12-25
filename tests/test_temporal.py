import pandas as pd
import pytest

from ficamais.temporal import (
    acompanhamento_completo,
    disponivel_no_corte,
    eventos_na_janela_alvo,
    historico_antes_do_corte,
    validar_sem_sobreposicao,
)


def test_disponibilidade_de_feature_respeita_corte():
    assert disponivel_no_corte("2018-01-10", "2018-02-01")
    assert not disponivel_no_corte("2018-02-05", "2018-02-01")
    assert not disponivel_no_corte(None, "2018-02-01")


def test_fronteiras_historico_e_alvo_semiaberto():
    eventos = pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "data_evento": ["2018-01-31", "2018-02-01", "2018-05-01", "2018-05-02"],
        }
    )
    historico = historico_antes_do_corte(eventos, "2018-02-01")
    alvo = eventos_na_janela_alvo(eventos, "2018-02-01", horizonte_dias=90)

    assert historico["id"].tolist() == [1]
    assert alvo["id"].tolist() == [2, 3]


def test_acompanhamento_e_sobreposicao_treino_validacao():
    assert not acompanhamento_completo("2018-02-01", 90, "2018-04-01")
    assert acompanhamento_completo("2018-02-01", 90, "2018-05-02")

    with pytest.raises(ValueError, match="invade a validação"):
        validar_sem_sobreposicao("2018-01-01", 180, "2018-05-01")
    validar_sem_sobreposicao("2018-01-01", 90, "2018-05-01")
