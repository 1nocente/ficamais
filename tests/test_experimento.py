from ficamais.experimento import (
    desenho_teste_ab,
    tamanho_amostra_contribuicao,
    tamanho_amostra_duas_proporcoes,
)


def test_tamanho_amostra_cresce_quando_efeito_diminui():
    grande = tamanho_amostra_duas_proporcoes(0.03, 0.01)
    pequeno = tamanho_amostra_duas_proporcoes(0.03, 0.005)
    assert pequeno > grande > 0


def test_tamanho_amostra_contribuicao():
    n = tamanho_amostra_contribuicao(desvio_contribuicao=50, efeito_medio_minimo=2)
    assert n > 0


def test_desenho_teste_ab_tem_guardrails_e_dimensionamento_duplo():
    desenho = desenho_teste_ab(
        0.03,
        0.01,
        desvio_contribuicao=50,
        efeito_medio_contribuicao=2,
    )
    assert desenho["n_total"] == 2 * desenho["n_por_grupo"]
    assert desenho["n_por_grupo"] == max(
        desenho["n_por_grupo_recompra"],
        desenho["n_por_grupo_contribuicao"],
    )
    assert "descadastro" in desenho["guardrails"]
