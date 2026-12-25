"""Testes focados para funções puras de scripts/auditar_fase0.py.

Não dependem de data/raw/ nem de CSVs reais. Usam dados sintéticos pequenos.
"""

import pandas as pd

from scripts.auditar_fase0 import (
    calcular_estatisticas_duplicatas,
    calcular_extremos_numericos,
    detectar_anomalias_cronologia,
    medir_join_direto,
)


def test_calcular_estatisticas_duplicatas_sem_repeticao():
    s = pd.Series(["a", "b", "c"], name="chave")
    r = calcular_estatisticas_duplicatas(s)
    assert r["linhas_totais"] == 3
    assert r["valores_distintos"] == 3
    assert r["linhas_excedentes_primeira_ocorrencia"] == 0
    assert r["chaves_que_se_repetem"] == 0


def test_calcular_estatisticas_duplicatas_com_repeticao():
    # "x" aparece 3 vezes, "y" aparece 2 vezes, "z" aparece 1 vez
    s = pd.Series(["x", "x", "x", "y", "y", "z"], name="chave")
    r = calcular_estatisticas_duplicatas(s)
    assert r["linhas_totais"] == 6
    assert r["valores_distintos"] == 3
    # excedentes = 6 - 3 = 3 (duas cópias extras de x + uma de y)
    assert r["linhas_excedentes_primeira_ocorrencia"] == 3
    # chaves que se repetem: x e y = 2
    assert r["chaves_que_se_repetem"] == 2


def test_calcular_estatisticas_duplicatas_com_nan():
    s = pd.Series([None, "a", "a"], name="chave")
    r = calcular_estatisticas_duplicatas(s)
    assert r["linhas_totais"] == 3
    assert r["valores_distintos"] == 1  # apenas "a"
    assert r["linhas_excedentes_primeira_ocorrencia"] == 2  # None + uma cópia extra de "a"
    assert r["chaves_que_se_repetem"] == 1


def test_calcular_extremos_numericos_vazio():
    s = pd.Series([], dtype="float64")
    r = calcular_extremos_numericos(s)
    assert r["minimo"] is None
    assert r["maximo"] is None
    assert r["mediana"] is None
    assert r["p99"] is None


def test_calcular_extremos_numericos_com_valores():
    s = pd.Series([0.0, 1.0, 2.0, 3.0, 100.0], name="v")
    r = calcular_extremos_numericos(s)
    assert r["negativos"] == 0
    assert r["zeros"] == 1
    assert r["minimo"] == 0.0
    assert r["maximo"] == 100.0
    assert r["mediana"] == 2.0


def test_calcular_extremos_numericos_com_negativos():
    s = pd.Series([-5.0, 0.0, 10.0], name="v")
    r = calcular_extremos_numericos(s)
    assert r["negativos"] == 1
    assert r["zeros"] == 1
    assert r["minimo"] == -5.0


def test_detectar_anomalias_cronologia_sem_anomalias():
    compra = pd.to_datetime(["2017-01-10", "2017-02-10"])
    aprovacao = pd.to_datetime(["2017-01-11", "2017-02-11"])
    entrega_cliente = pd.to_datetime(["2017-01-15", "2017-02-15"])
    review = pd.to_datetime(["2017-01-20", "2017-02-20"])
    r = detectar_anomalias_cronologia(
        compra=compra,
        aprovacao=aprovacao,
        entrega_transportador=None,
        entrega_cliente=entrega_cliente,
        review_criacao=review,
    )
    assert r["aprovacao_antes_da_compra"]["anomalias"] == 0
    assert r["entrega_cliente_antes_da_compra"]["anomalias"] == 0
    assert r["review_antes_da_compra"]["anomalias"] == 0
    assert r["review_antes_da_entrega_cliente"]["anomalias"] == 0


def test_detectar_anomalias_cronologia_com_anomalias():
    compra = pd.to_datetime(["2017-01-10", "2017-01-10"])
    aprovacao = pd.to_datetime(["2017-01-09", "2017-01-11"])  # primeira aprovação antes da compra
    entrega_cliente = pd.to_datetime(["2017-01-09", "2017-01-15"])  # primeira entrega antes da compra
    review = pd.to_datetime(["2017-01-08", "2017-01-20"])  # primeira review antes da compra e antes da entrega
    r = detectar_anomalias_cronologia(
        compra=compra,
        aprovacao=aprovacao,
        entrega_transportador=None,
        entrega_cliente=entrega_cliente,
        review_criacao=review,
    )
    assert r["aprovacao_antes_da_compra"]["anomalias"] == 1
    assert r["aprovacao_antes_da_compra"]["denominador_datas_presentes"] == 2
    assert r["entrega_cliente_antes_da_compra"]["anomalias"] == 1
    assert r["review_antes_da_compra"]["anomalias"] == 1
    assert r["review_antes_da_entrega_cliente"]["anomalias"] == 1


def test_detectar_anomalias_cronologia_ignorando_ausentes():
    compra = pd.to_datetime(["2017-01-10", None])
    aprovacao = pd.to_datetime(["2017-01-09", None])
    r = detectar_anomalias_cronologia(
        compra=compra,
        aprovacao=aprovacao,
        entrega_transportador=None,
        entrega_cliente=None,
        review_criacao=None,
    )
    assert r["aprovacao_antes_da_compra"]["denominador_datas_presentes"] == 1
    assert r["aprovacao_antes_da_compra"]["anomalias"] == 1


def test_medir_join_direto_sem_pagamentos():
    n_items = {"o1": 2, "o2": 1}
    n_payments = {}
    r = medir_join_direto({}, n_items, n_payments)
    assert r["orders_com_items_e_payments"] == 0
    assert r["linhas_join_direto_orders_items_payments"] == 0


def test_medir_join_direto_com_items_e_payments():
    # o1: 2 items x 3 payments = 6 linhas; o2: 1 item x 1 payment = 1 linha; total 7
    n_items = {"o1": 2, "o2": 1}
    n_payments = {"o1": 3, "o2": 1}
    r = medir_join_direto({}, n_items, n_payments)
    assert r["orders_com_items_e_payments"] == 2
    assert r["linhas_join_direto_orders_items_payments"] == 7


def test_medir_join_direto_apenas_orders_com_ambos():
    # o3 tem só items, não entra no join
    n_items = {"o1": 2, "o3": 5}
    n_payments = {"o1": 1}
    r = medir_join_direto({}, n_items, n_payments)
    assert r["orders_com_items_e_payments"] == 1
    assert r["linhas_join_direto_orders_items_payments"] == 2
