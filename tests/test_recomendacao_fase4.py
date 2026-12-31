"""Testes da Fase 4: métricas à mão, vazamento, transição e cold start."""

import math
from collections import Counter

import pandas as pd

from ficamais.recomendacao import (
    historico_e_alvo,
    metricas_cliente,
    recomendar_transicao,
)


def test_metricas_calculadas_a_mao():
    m = metricas_cliente(["a", "b", "c", "d"], {"b", "d"}, ks=(1, 3))
    assert m["recall@1"] == 0.0
    assert m["recall@3"] == 0.5
    assert m["precision@3"] == 1 / 3
    assert m["hitrate@3"] == 1.0
    dcg = 1 / math.log2(3)
    ideal = 1 + 1 / math.log2(3)
    assert abs(m["ndcg@3"] - dcg / ideal) < 1e-12
    assert abs(m["map@10"] - (1 / 2 + 2 / 4) / 2) < 1e-12


def test_historico_e_alvo_sem_vazamento():
    fato = pd.DataFrame(
        {
            "eh_elegivel_principal": [True, True, True, True],
            "customer_unique_id": ["x", "x", "x", "x"],
            "order_purchase_timestamp": pd.to_datetime(
                ["2018-02-01", "2018-03-01", "2018-08-28", "2018-09-15"]
            ),
            "categorias_pedido": [["a"], ["b"], ["c"], ["d"]],
        }
    )
    historico, alvo, ultima = historico_e_alvo(fato, pd.Timestamp("2018-03-01"))
    assert historico["x"] == {"a": 1, "b": 1}
    assert alvo["x"] == {"c"}
    assert ultima["x"] == "b"


def test_transicao_difere_da_popularidade():
    pop = ["a", "b", "c", "d"]
    contagem = {"a": Counter({"d": 50, "b": 1})}
    lista, fallback = recomendar_transicao("a", contagem, pop, k=4)
    assert not fallback
    assert lista[0] == "d"
    assert lista != pop


def test_transicao_cold_start_fallback():
    pop = ["a", "b", "c"]
    lista, fallback = recomendar_transicao(None, {}, pop, k=3)
    assert fallback
    assert lista == pop
