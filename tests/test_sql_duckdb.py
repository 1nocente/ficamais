"""Testes da camada SQL com base sintética, sem depender de data/raw/."""

from __future__ import annotations

import pandas as pd
import pytest

from ficamais.sql_duckdb import conectar, resumir_agregado


@pytest.fixture()
def conexao():
    con = conectar()
    con.execute(
        """
        CREATE TABLE itens AS SELECT * FROM (VALUES
            ('o1', 100.0, 10.0), ('o1', 50.0, 5.0), ('o2', 80.0, 8.0)
        ) AS t(order_id, price, freight_value);
        CREATE TABLE pagamentos AS SELECT * FROM (VALUES
            ('o1', 100.0), ('o1', 65.0), ('o2', 88.0)
        ) AS t(order_id, payment_value);
        """
    )
    return con


def test_fato_nao_multiplica_receita(conexao):
    df = conexao.execute(
        """
        WITH itens_agregados AS (
            SELECT order_id, SUM(price) AS merc, SUM(freight_value) AS frete
            FROM itens GROUP BY order_id
        ),
        pagamentos_agregados AS (
            SELECT order_id, SUM(payment_value) AS pago
            FROM pagamentos GROUP BY order_id
        )
        SELECT i.order_id, i.merc + i.frete AS total_itens, p.pago
        FROM itens_agregados i
        JOIN pagamentos_agregados p ON p.order_id = i.order_id
        ORDER BY i.order_id
        """
    ).df()
    assert len(df) == 2
    assert df.loc[df.order_id == "o1", "pago"].iloc[0] == 165.0
    assert df.loc[df.order_id == "o1", "total_itens"].iloc[0] == 165.0


def test_resumo_agregado_sem_ids():
    df = pd.DataFrame(
        {
            "order_id": ["a", "b", "b"],
            "customer_unique_id": ["x", "y", "y"],
            "valor_pago": [10.0, 20.0, 30.0],
        }
    )
    resumo = resumir_agregado(df)
    assert resumo["n_linhas"] == 3
    assert resumo["order_id_distintos"] == 2
    assert resumo["customer_unique_id_distintos"] == 2
    assert resumo["valor_pago"]["soma"] == 60.0
    texto = str(resumo)
    assert "'a'" not in texto and "'x'" not in texto
