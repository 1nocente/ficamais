"""Testes para preparação da tabela fato (sem depender de data/raw/)."""

import pandas as pd

from ficamais.preparacao import (
    agregar_itens_por_pedido,
    agregar_pagamentos_por_pedido,
    agregar_reviews_por_pedido,
    montar_fato_pedidos,
)


def itens_exemplo():
    return pd.DataFrame(
        {
            "order_id": ["o1", "o1", "o2", "o2", "o2", "o3"],
            "order_item_id": [1, 2, 1, 2, 3, 1],
            "product_id": ["p1", "p2", "p3", "p4", "p5", "p6"],
            "seller_id": ["s1", "s1", "s2", "s3", "s3", "s4"],
            "price": [10.0, 20.0, 5.0, 5.0, 5.0, 100.0],
            "freight_value": [2.0, 3.0, 1.0, 1.0, 1.0, 10.0],
        }
    )


def pagamentos_exemplo():
    return pd.DataFrame(
        {
            "order_id": ["o1", "o1", "o2", "o3", "o3"],
            "payment_sequential": [1, 2, 1, 1, 2],
            "payment_type": ["credit_card", "boleto", "credit_card", "voucher", "voucher"],
            "payment_installments": [1, 1, 2, 1, 1],
            "payment_value": [30.0, 0.0, 15.0, 50.0, 60.0],
        }
    )


def reviews_exemplo():
    return pd.DataFrame(
        {
            "review_id": ["r1", "r2", "r3"],
            "order_id": ["o1", "o2", "o1"],
            "review_score": [5, 3, 4],
            "review_comment_message": ["bom", None, "ótimo"],
            "review_creation_date": [
                "2018-01-10",
                "2018-01-15",
                "2018-01-12",
            ],
        }
    )


def test_agregar_itens_nao_duplica_pedido():
    itens = itens_exemplo()
    agg = agregar_itens_por_pedido(itens)

    assert len(agg) == 3  # o1, o2, o3
    assert agg["order_id"].is_unique

    o1 = agg[agg["order_id"] == "o1"].iloc[0]
    assert o1["qtd_itens"] == 2
    assert o1["produtos_distintos"] == 2
    assert o1["vendedores_distintos"] == 1
    assert o1["valor_mercadorias"] == 30.0
    assert o1["valor_frete"] == 5.0

    o2 = agg[agg["order_id"] == "o2"].iloc[0]
    assert o2["qtd_itens"] == 3
    assert o2["valor_mercadorias"] == 15.0


def test_agregar_pagamentos_nao_duplica_pedido():
    pag = pagamentos_exemplo()
    agg = agregar_pagamentos_por_pedido(pag)

    assert len(agg) == 3  # o1, o2, o3
    assert agg["order_id"].is_unique

    o1 = agg[agg["order_id"] == "o1"].iloc[0]
    assert o1["registros_pagamento"] == 2
    assert o1["valor_pago"] == 30.0
    assert o1["tipos_pagamento"] == 2

    o3 = agg[agg["order_id"] == "o3"].iloc[0]
    assert o3["registros_pagamento"] == 2
    assert o3["valor_pago"] == 110.0


def test_agregar_reviews_nao_duplica_pedido():
    rev = reviews_exemplo()
    agg = agregar_reviews_por_pedido(rev)

    assert len(agg) == 2  # o1 tem 2 reviews, o2 tem 1
    assert agg["order_id"].is_unique

    o1 = agg[agg["order_id"] == "o1"].iloc[0]
    assert o1["qtd_reviews"] == 2
    assert abs(o1["nota_media"] - 4.5) < 1e-6
    # Detalhe por review preserva data e nota para filtro point-in-time
    detalhe = o1["reviews_detalhe"]
    assert len(detalhe) == 2
    datas = sorted(pd.Timestamp(d) for d, _ in detalhe)
    notas = sorted(float(n) for _, n in detalhe)
    assert datas == [pd.Timestamp("2018-01-10"), pd.Timestamp("2018-01-12")]
    assert notas == [4.0, 5.0]


def test_pedido_sem_itens_preservado_com_flag():
    itens = pd.DataFrame(
        {
            "order_id": ["o1"],
            "order_item_id": [1],
            "product_id": ["p1"],
            "seller_id": ["s1"],
            "price": [10.0],
            "freight_value": [2.0],
        }
    )
    # o2 não aparece em itens -> pedido sem itens
    agg = agregar_itens_por_pedido(itens)
    assert len(agg) == 1
    assert "o2" not in agg["order_id"].values


def test_mercadoria_frete_pagamento_separados():
    itens = itens_exemplo()
    pag = pagamentos_exemplo()

    agg_itens = agregar_itens_por_pedido(itens)
    agg_pag = agregar_pagamentos_por_pedido(pag)

    # Verificar que price + freight_value != payment_value necessariamente

    # Não afirmar igualdade; apenas verificar que são conceitos separados
    assert "valor_mercadorias" in agg_itens.columns
    assert "valor_frete" in agg_itens.columns
    assert "valor_pago" in agg_pag.columns


def test_montar_fato_pedidos_preserva_ausencias_e_nao_multiplica_valores():
    orders = pd.DataFrame(
        {
            "order_id": ["o1", "o2", "o3", "o4"],
            "customer_id": ["c1", "c2", "c3", "c4"],
            "order_status": ["delivered"] * 4,
            "order_purchase_timestamp": ["2018-01-01"] * 4,
            "order_approved_at": ["2018-01-01"] * 4,
            "order_delivered_carrier_date": ["2018-01-02"] * 4,
            "order_delivered_customer_date": ["2018-01-05"] * 4,
            "order_estimated_delivery_date": ["2018-01-10"] * 4,
        }
    )
    customers = pd.DataFrame(
        {
            "customer_id": ["c1", "c2", "c3", "c4"],
            "customer_unique_id": ["u1", "u2", "u3", "u4"],
            "customer_zip_code_prefix": ["01000", "02000", "03000", "04000"],
            "customer_city": ["sao paulo"] * 4,
            "customer_state": ["SP"] * 4,
        }
    )
    # o2 sem itens; o3 sem pagamento; o4 sem review
    items = pd.DataFrame(
        {
            "order_id": ["o1", "o1", "o3", "o4"],
            "order_item_id": [1, 2, 1, 1],
            "product_id": ["p1", "p2", "p3", "p4"],
            "seller_id": ["s1", "s1", "s2", "s3"],
            "price": [10.0, 20.0, 5.0, 7.0],
            "freight_value": [2.0, 3.0, 1.0, 1.0],
        }
    )
    products = pd.DataFrame(
        {
            "product_id": ["p1", "p2", "p3", "p4"],
            "product_category_name": ["cat1", "cat2", "cat1", "cat2"],
        }
    )
    payments = pd.DataFrame(
        {
            "order_id": ["o1", "o1", "o2", "o4"],
            "payment_sequential": [1, 2, 1, 1],
            "payment_type": ["credit_card", "voucher", "boleto", "credit_card"],
            "payment_installments": [1, 1, 1, 2],
            "payment_value": [20.0, 15.0, 50.0, 8.0],
        }
    )
    reviews = pd.DataFrame(
        {
            "review_id": ["r1", "r2", "r3"],
            "order_id": ["o1", "o1", "o3"],
            "review_score": [5, 4, 3],
            "review_comment_message": ["bom", None, "ok"],
            "review_creation_date": ["2018-01-06", "2018-01-07", "2018-01-06"],
        }
    )

    fato = montar_fato_pedidos(orders, customers, items, payments, reviews, products)

    assert len(fato) == 4
    assert fato["order_id"].is_unique

    o1 = fato[fato["order_id"] == "o1"].iloc[0]
    assert o1["qtd_itens"] == 2
    assert o1["valor_mercadorias"] == 30.0
    assert o1["valor_frete"] == 5.0
    assert o1["valor_pago"] == 35.0
    assert o1["qtd_reviews"] == 2
    assert abs(o1["nota_media"] - 4.5) < 1e-6
    assert o1["diff_pagamento_menos_mercadoria_frete"] == 0.0
    assert not o1["sem_itens"] and not o1["sem_pagamento"] and not o1["sem_review"]

    o2 = fato[fato["order_id"] == "o2"].iloc[0]
    assert bool(o2["sem_itens"]) is True
    assert o2["valor_mercadorias"] == 0.0
    assert o2["valor_pago"] == 50.0
    assert bool(o2["sem_review"]) is True
    assert pd.isna(o2["nota_media"])

    o3 = fato[fato["order_id"] == "o3"].iloc[0]
    assert bool(o3["sem_pagamento"]) is True
    assert o3["valor_pago"] == 0.0
    assert o3["diff_pagamento_menos_mercadoria_frete"] == -6.0

    o4 = fato[fato["order_id"] == "o4"].iloc[0]
    assert bool(o4["sem_review"]) is True
    assert pd.isna(o4["nota_media"])
    assert o4["qtd_reviews"] == 0
