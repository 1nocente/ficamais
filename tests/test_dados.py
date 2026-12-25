import pandas as pd

from ficamais.dados import agregar_itens_por_pedido, agregar_pagamentos_por_pedido


def test_agregacoes_preservam_um_pedido_sem_multiplicar_receita():
    itens = pd.DataFrame(
        {
            "order_id": ["p1", "p1"],
            "product_id": ["a", "b"],
            "seller_id": ["s1", "s2"],
            "price": [60.0, 40.0],
            "freight_value": [10.0, 5.0],
        }
    )
    pagamentos = pd.DataFrame(
        {
            "order_id": ["p1", "p1", "p1"],
            "payment_type": ["credit_card", "voucher", "credit_card"],
            "payment_installments": [3, 1, 2],
            "payment_value": [70.0, 20.0, 25.0],
        }
    )

    itens_agregados = agregar_itens_por_pedido(itens)
    pagamentos_agregados = agregar_pagamentos_por_pedido(pagamentos)

    assert len(itens_agregados) == 1
    assert itens_agregados.loc[0, "valor_mercadorias"] == 100.0
    assert itens_agregados.loc[0, "valor_frete"] == 15.0
    assert len(pagamentos_agregados) == 1
    assert pagamentos_agregados.loc[0, "valor_pago"] == 115.0
    assert pagamentos_agregados.loc[0, "registros_pagamento"] == 3
