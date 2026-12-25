import pandas as pd

from ficamais.coortes import construir_coorte


def pedidos_exemplo():
    return pd.DataFrame(
        {
            "customer_unique_id": ["ana", "ana", "bruno", "carla"],
            "data_compra": ["2018-01-10", "2018-04-15", "2018-01-20", "2018-02-01"],
            "valor": [100.0, 80.0, 200.0, 50.0],
        }
    )


def test_coorte_marca_recompra_e_nao_recompra_com_janela_completa():
    coorte = construir_coorte(
        pedidos_exemplo(),
        "2018-03-01",
        horizonte_dias=90,
        fim_observacao="2018-06-01",
    ).set_index("customer_unique_id")

    assert coorte.loc["ana", "rotulo_recompra"] == 1
    assert coorte.loc["bruno", "rotulo_recompra"] == 0
    assert not coorte.loc["bruno", "censurado"]
    assert coorte.loc["ana", "pedidos_historico"] == 1


def test_coorte_censura_quem_nao_teve_janela_completa():
    coorte = construir_coorte(
        pedidos_exemplo(),
        "2018-03-01",
        horizonte_dias=180,
        fim_observacao="2018-05-01",
    ).set_index("customer_unique_id")

    assert pd.isna(coorte.loc["bruno", "rotulo_recompra"])
    assert coorte.loc["bruno", "censurado"]
    assert coorte.loc["ana", "rotulo_recompra"] == 1
