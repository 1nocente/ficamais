import pandas as pd

from ficamais.rfm import resumo_btyd


def test_resumo_btyd_separa_primeira_compra_das_repetidas():
    pedidos = pd.DataFrame(
        {
            "customer_unique_id": ["ana", "ana", "ana", "bruno"],
            "data_compra": ["2018-01-01", "2018-01-31", "2018-03-02", "2018-02-01"],
            "valor": [100.0, 80.0, 60.0, 50.0],
        }
    )
    resumo = resumo_btyd(pedidos, "2018-04-01").set_index("customer_unique_id")

    assert resumo.loc["ana", "frequency"] == 2
    assert resumo.loc["ana", "recency"] == 60
    assert resumo.loc["ana", "T"] == 90
    assert resumo.loc["ana", "monetary_value"] == 70.0
    assert resumo.loc["bruno", "frequency"] == 0
    assert resumo.loc["bruno", "monetary_value"] == 0.0
