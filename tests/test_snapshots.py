"""Testes para snapshots mensais e desfechos (sem depender de data/raw/)."""

import pandas as pd

from ficamais.snapshots import (
    classificar_cliente,
    construir_snapshot,
    cortes_mensais,
    eh_delivered,
    eh_elegivel_principal,
)


def fatop_exemplo():
    """Fato sintético com clientes incidente e prevalente."""
    return pd.DataFrame(
        {
            "order_id": [1, 2, 3, 4, 5, 6, 7, 8],
            "customer_id": ["c1", "c1", "c2", "c3", "c4", "c5", "c6", "c7"],
            "customer_unique_id": ["ana", "ana", "bruno", "carla", "diana", "elena", "felipe", "gabriela"],
            "order_purchase_timestamp": pd.to_datetime(
                [
                    "2016-12-01",  # ana: antes de 2017 (prevalente)
                    "2017-03-10",  # ana: depois do corte 2017-02-01
                    "2017-01-15",  # bruno: incidente, primeira compra
                    "2017-02-20",  # carla: incidente
                    "2017-06-01",  # diana: incidente
                    "2017-06-15",  # elena: incidente
                    "2017-07-01",  # felipe: incidente
                    "2017-07-05",  # gabriela: incidente
                ]
            ),
            "order_status": [
                "delivered",
                "delivered",
                "delivered",
                "delivered",
                "delivered",
                "delivered",
                "canceled",  # não elegível
                "delivered",
            ],
            "valor_mercadorias": [100.0, 80.0, 200.0, 50.0, 300.0, 150.0, 90.0, 70.0],
            "valor_frete": [10.0, 8.0, 20.0, 5.0, 30.0, 15.0, 9.0, 7.0],
            "valor_pago": [110.0, 88.0, 220.0, 55.0, 330.0, 165.0, 99.0, 77.0],
            "qtd_itens": [1, 1, 2, 1, 3, 1, 1, 1],
            "eh_delivered": [True, True, True, True, True, True, False, True],
            "sem_itens": [False] * 8,
            "sem_pagamento": [False] * 8,
            "sem_review": [True] * 8,
            "qtd_reviews": [0] * 8,
            "nota_media": [pd.NA] * 8,
            "primeira_review_criacao": [pd.NaT] * 8,
        }
    )


def fatop_fronteiras():
    """Fato sintético mínimo para fronteiras exatas de corte e horizonte."""
    return pd.DataFrame(
        {
            "order_id": [1, 2, 3, 4, 5, 6, 7],
            "customer_unique_id": ["x", "x", "y", "z", "z", "w", "w"],
            "order_purchase_timestamp": pd.to_datetime(
                [
                    "2017-01-15",  # x: história
                    "2017-02-01 00:00:00",  # x: exatamente no corte -> alvo
                    "2017-02-01 00:00:00",  # y: só compra no corte, sem história -> fora
                    "2017-01-10",  # z: história
                    "2017-05-02 00:00:00",  # z: exatamente corte+90 -> fora do alvo
                    "2017-01-10",  # w: história
                    "2017-05-01 23:59:59",  # w: 1s antes de corte+90 -> alvo
                ],
                format="mixed",
            ),
            "order_status": ["delivered"] * 7,
            "valor_mercadorias": [10.0] * 7,
            "valor_frete": [1.0] * 7,
            "valor_pago": [11.0] * 7,
            "eh_delivered": [True] * 7,
        }
    )


def test_cortes_mensais_intervalo():
    cortes = cortes_mensais("2017-02-01", "2018-08-01")
    assert cortes[0] == pd.Timestamp("2017-02-01")
    assert cortes[-1] == pd.Timestamp("2018-08-01")
    assert len(cortes) == 19  # fev/2017 a ago/2018


def test_compra_exatamente_no_corte_entra_no_alvo_nao_historia():
    snapshot = construir_snapshot(fatop_fronteiras(), pd.Timestamp("2017-02-01"), 90)

    # y só tem compra no corte: não tem história < corte, então não entra
    assert "y" not in set(snapshot["customer_unique_id"])

    x = snapshot[snapshot["customer_unique_id"] == "x"].iloc[0]
    assert x["pedidos_historico"] == 1
    assert x["compra_unica_ate_corte"]
    assert x["compras_futuras"] == 1
    assert x["primeira_recompra"] == pd.Timestamp("2017-02-01")
    assert bool(x["recomprou"]) is True


def test_compra_exatamente_em_corte_mais_horizonte_fora_do_alvo():
    snapshot = construir_snapshot(fatop_fronteiras(), pd.Timestamp("2017-02-01"), 90)

    z = snapshot[snapshot["customer_unique_id"] == "z"].iloc[0]
    # compra em 2017-05-02 00:00 = corte + 90 dias: semiaberto, fora do alvo
    assert z["compras_futuras"] == 0
    assert bool(z["recomprou"]) is False
    assert bool(z["janela_completa"]) is True
    assert z["rotulo_recompra"] == 0

    w = snapshot[snapshot["customer_unique_id"] == "w"].iloc[0]
    # compra 1 segundo antes de corte+90 entra no alvo
    assert w["compras_futuras"] == 1
    assert bool(w["recomprou"]) is True


def test_snapshot_imaturo_eh_censurado_nao_negativo():
    fatop = fatop_exemplo()
    corte = pd.Timestamp("2018-05-01")  # horizonte 180 ultrapassa 2018-09-01
    snapshot = construir_snapshot(fatop, corte, horizonte_dias=180)

    assert len(snapshot) > 0
    assert (snapshot["janela_completa"] == False).all()
    assert (snapshot["recomprou"] == False).all()
    # Nenhum cliente sem recompra pode receber rótulo 0 em janela incompleta
    assert snapshot["rotulo_recompra"].isna().all()
    assert (snapshot["censurado"] == True).all()


def test_alvo_limitado_fim_observacao_ignora_compra_apos_2018_09_01():
    fatop = fatop_exemplo().copy()
    # ana: compra de história antes do corte e compra depois de 2018-09-01
    fatop.loc[0, "order_purchase_timestamp"] = pd.Timestamp("2018-07-01")
    fatop.loc[1, "order_purchase_timestamp"] = pd.Timestamp("2018-09-05")
    snapshot = construir_snapshot(fatop, pd.Timestamp("2018-08-01"), horizonte_dias=180)

    ana = snapshot[snapshot["customer_unique_id"] == "ana"].iloc[0]
    assert ana["pedidos_historico"] == 1
    assert bool(ana["janela_completa"]) is False
    assert ana["compras_futuras"] == 0
    assert bool(ana["recomprou"]) is False
    assert pd.isna(ana["rotulo_recompra"])
    assert bool(ana["censurado"]) is True


def test_review_depois_do_corte_nao_entra_feature():
    fatop = fatop_exemplo().copy()
    detalhes = [[] for _ in range(len(fatop))]
    # ana, pedido 1 (histórico no corte 2017-02-01): uma review antes, uma depois
    detalhes[0] = [
        (pd.Timestamp("2017-01-10"), 5.0),
        (pd.Timestamp("2017-03-01"), 1.0),
    ]
    # bruno, pedido 3 (histórico): review só depois do corte
    detalhes[2] = [(pd.Timestamp("2017-03-05"), 1.0)]
    fatop["reviews_detalhe"] = detalhes

    snapshot = construir_snapshot(fatop, pd.Timestamp("2017-02-01"), horizonte_dias=90)

    ana = snapshot[snapshot["customer_unique_id"] == "ana"].iloc[0]
    assert ana["qtd_reviews_historico"] == 1
    assert float(ana["nota_media_historico"]) == 5.0

    bruno = snapshot[snapshot["customer_unique_id"] == "bruno"].iloc[0]
    assert bruno["qtd_reviews_historico"] == 0
    assert pd.isna(bruno["nota_media_historico"])


def test_review_futura_sem_detalhe_tambem_excluida():
    fatop = fatop_exemplo().copy()
    fatop["qtd_reviews"] = [1] + [0] * 7
    fatop["nota_media"] = [1.0] + [pd.NA] * 7
    fatop["primeira_review_criacao"] = pd.to_datetime(
        ["2017-03-01", None, None, None, None, None, None, None]
    )
    snapshot = construir_snapshot(fatop, pd.Timestamp("2017-02-01"), horizonte_dias=90)
    ana = snapshot[snapshot["customer_unique_id"] == "ana"].iloc[0]
    assert ana["qtd_reviews_historico"] == 0
    assert pd.isna(ana["nota_media_historico"])


def test_entrega_atraso_depois_do_corte_nao_entra_feature():
    fatop = fatop_exemplo().copy()
    compras = pd.to_datetime(
        [
            "2016-12-01",
            "2017-03-10",
            "2017-01-15",
            "2017-01-20",
            "2017-06-01",
            "2017-06-15",
            "2017-07-01",
            "2017-07-05",
        ]
    )
    # ana (pedido 1, compra antes do corte) entregue DEPOIS do corte
    # bruno (pedido 3, compra antes do corte) entregue antes, 2 dias de atraso
    entregue = pd.to_datetime(
        [
            "2017-02-10",
            "2017-03-20",
            "2017-01-20",
            "2017-01-25",
            "2017-06-10",
            "2017-06-20",
            "2017-07-10",
            "2017-07-15",
        ]
    )
    estimado = pd.to_datetime(
        [
            "2017-02-01",
            "2017-03-15",
            "2017-01-18",
            "2017-01-30",
            "2017-06-15",
            "2017-06-25",
            "2017-07-15",
            "2017-07-20",
        ]
    )
    fatop["order_delivered_customer_date"] = entregue
    fatop["order_estimated_delivery_date"] = estimado
    # coerência: coluna de compra veio do fixture original; use as datas de compra
    fatop["order_purchase_timestamp"] = compras

    snapshot = construir_snapshot(fatop, pd.Timestamp("2017-02-01"), horizonte_dias=90)

    ana = snapshot[snapshot["customer_unique_id"] == "ana"].iloc[0]
    assert pd.isna(ana["atraso_medio_dias"])
    assert pd.isna(ana["entrega_no_prazo_media"])

    bruno = snapshot[snapshot["customer_unique_id"] == "bruno"].iloc[0]
    assert float(bruno["atraso_medio_dias"]) == 2.0
    assert float(bruno["entrega_no_prazo_media"]) == 0.0


def test_classificar_cliente_incidente_observado():
    grupo = classificar_cliente(pd.Timestamp("2017-03-01"), False)
    assert grupo == "incidente_observado"


def test_classificar_cliente_prevalente_antes_2017():
    grupo = classificar_cliente(pd.Timestamp("2016-12-01"), False)
    assert grupo == "prevalente"


def test_classificar_cliente_prevalente_com_historico_antes_2017():
    grupo = classificar_cliente(pd.Timestamp("2017-03-01"), True)
    assert grupo == "prevalente"


def test_snapshot_classifica_incidente_e_prevalente():
    snapshot = construir_snapshot(fatop_exemplo(), pd.Timestamp("2017-03-01"), 90)
    ana = snapshot[snapshot["customer_unique_id"] == "ana"].iloc[0]
    bruno = snapshot[snapshot["customer_unique_id"] == "bruno"].iloc[0]
    carla = snapshot[snapshot["customer_unique_id"] == "carla"].iloc[0]
    assert ana["grupo_cliente"] == "prevalente"
    assert bruno["grupo_cliente"] == "incidente_observado"
    assert carla["grupo_cliente"] == "incidente_observado"


def test_eh_elegivel_principal_exclui_canceled_unavailable():
    status = pd.Series(["delivered", "canceled", "unavailable", "shipped", "created"])
    resultado = eh_elegivel_principal(status)
    assert resultado.tolist() == [True, False, False, True, True]


def test_eh_delivered_apenas_delivered():
    status = pd.Series(["delivered", "shipped", "canceled"])
    resultado = eh_delivered(status)
    assert resultado.tolist() == [True, False, False]


def test_joins_preservam_pedidos_sem_duplicacao():
    fatop = fatop_exemplo()
    assert fatop["order_id"].is_unique
    assert len(fatop) == 8


def test_snapshot_elegibilidade_delivered_confirmacao_antes_do_corte_e_janela():
    fatop = fatop_exemplo().copy()
    fatop["order_delivered_customer_date"] = pd.to_datetime(
        [
            "2016-12-10",  # ana pedido 1: confirmado antes do corte
            "2017-03-20",  # ana pedido 2: confirmado dentro de 90 dias
            pd.NaT,  # bruno: delivered sem data de entrega -> excluído
            "2017-02-25",
            "2017-06-10",
            "2017-06-20",
            pd.NaT,
            "2017-07-15",
        ]
    )
    snapshot = construir_snapshot(
        fatop, pd.Timestamp("2017-02-01"), horizonte_dias=90, elegibilidade="delivered"
    )
    # Só ana tem entrega confirmada antes do corte 2017-02-01
    assert set(snapshot["customer_unique_id"]) == {"ana"}
    ana = snapshot.iloc[0]
    assert ana["compras_futuras"] == 1
    assert bool(ana["recomprou"]) is True

    # Se a entrega da recompra ocorre após corte+horizonte, não conta no alvo delivered
    fatop2 = fatop.copy()
    fatop2.loc[1, "order_delivered_customer_date"] = pd.Timestamp("2017-05-03")
    snapshot2 = construir_snapshot(
        fatop2, pd.Timestamp("2017-02-01"), horizonte_dias=90, elegibilidade="delivered"
    )
    ana2 = snapshot2.iloc[0]
    assert ana2["compras_futuras"] == 0
    assert bool(ana2["recomprou"]) is False
