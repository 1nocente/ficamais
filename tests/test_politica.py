import pandas as pd
import pytest

from ficamais.politica import (
    CenarioIncentivo,
    classificar_cliente,
    ganho_esperado,
    selecionar_por_orcamento,
)


def test_exemplos_economicos_do_manual():
    emissao_negativa = CenarioIncentivo(
        probabilidade_natural=0.10,
        delta=0.02,
        contribuicao_por_recompra=100,
        mecanismo="emissao",
        custo_emitido=3,
    )
    emissao_positiva = CenarioIncentivo(
        probabilidade_natural=0.10,
        delta=0.05,
        contribuicao_por_recompra=100,
        mecanismo="emissao",
        custo_emitido=3,
    )
    resgate = CenarioIncentivo(
        probabilidade_natural=0.10,
        delta=0.05,
        contribuicao_por_recompra=100,
        mecanismo="resgate",
        desconto=10,
        taxa_resgate_condicional=1,
    )

    assert ganho_esperado(emissao_negativa) == pytest.approx(-1)
    assert ganho_esperado(emissao_positiva) == pytest.approx(2)
    assert ganho_esperado(resgate) == pytest.approx(3.5)


def test_cenario_invalido_quando_probabilidade_passa_de_um():
    cenario = CenarioIncentivo(
        probabilidade_natural=0.98,
        delta=0.05,
        contribuicao_por_recompra=100,
    )
    with pytest.raises(ValueError, match="não pode passar de 1"):
        ganho_esperado(cenario)


def test_classifica_quatro_segmentos():
    volta = classificar_cliente(0.90, 0.02, 200, 60, 10)
    recuperavel = classificar_cliente(0.30, 0.20, 200, 100, 10)
    quebrou = classificar_cliente(0.30, 0.20, 200, 100, 10, experiencia_ruim=True)
    foi = classificar_cliente(0.05, 0.02, 20, 30, 15)

    assert volta.segmento == "volta_sozinha"
    assert recuperavel.segmento == "recuperavel_valiosa"
    assert quebrou.segmento == "experiencia_quebrou"
    assert foi.segmento == "provavelmente_foi"


def test_seleciona_por_orcamento_esperado_e_garantido():
    candidatos = pd.DataFrame(
        {
            "cliente": ["a", "b", "c"],
            "ganho_esperado": [30.0, 20.0, 100.0],
            "custo_esperado": [10.0, 10.0, 5.0],
            "exposicao_maxima": [10.0, 10.0, 50.0],
        }
    )
    esperado = selecionar_por_orcamento(candidatos, orcamento=20, tipo_orcamento="esperado")
    garantido = selecionar_por_orcamento(candidatos, orcamento=20, tipo_orcamento="garantido")

    assert esperado["cliente"].tolist() == ["c", "a"]
    assert garantido["cliente"].tolist() == ["a", "b"]
    assert garantido["exposicao_maxima_acumulada"].max() == 20
