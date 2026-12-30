"""Testes para Kaplan-Meier puro (sem depender de data/raw/)."""

import math

import pandas as pd
import pytest

from ficamais.kaplan_meier import (
    kaplan_meier_puro,
    montar_tempos_eventos_km,
    preparar_dados_km,
)


def test_km_exemplo_pequeno_sem_censura():
    # 5 clientes, todos com evento em tempos 10, 20, 30, 40, 50
    tempos = [10, 20, 30, 40, 50]
    eventos = [1, 1, 1, 1, 1]
    km = kaplan_meier_puro(tempos, eventos, tempos_avaliacao=[30])

    assert km["clientes"] == 5
    assert km["eventos"] == 5
    assert km["censurados"] == 0
    # Em t=30, 3 eventos ocorreram (10, 20, 30), S(30) = (4/5)*(3/4)*(2/3) = 0.4
    p30 = km["pontos_avaliacao"][30]
    assert abs(p30["probabilidade_evento"] - 0.6) < 1e-6
    assert p30["probabilidade_evento_percentual"] == 60.0
    assert p30["populacao_em_risco"] == 3  # tempos >= 30: 30, 40, 50


def test_km_exemplo_calculado_a_mao_com_censura_t0_e_escala():
    # 7 clientes: eventos em 0,0,10,20; censurados em 15,25,30
    tempos = [0, 0, 10, 15, 20, 25, 30]
    eventos = [1, 1, 1, 0, 1, 0, 0]
    km = kaplan_meier_puro(tempos, eventos, tempos_avaliacao=[0, 10, 20, 30])

    assert km["clientes"] == 7
    assert km["eventos"] == 4
    assert km["censurados"] == 3
    assert km["eventos_em_t0"] == 2
    assert km["censurados_em_t0"] == 0

    p0 = km["pontos_avaliacao"][0]
    # t=0: 2 eventos de 7 -> S=5/7, P(evento)=2/7
    assert abs(p0["sobrevivencia"] - 5 / 7) < 1e-6
    assert abs(p0["probabilidade_evento"] - 2 / 7) < 1e-6
    assert abs(p0["probabilidade_evento_percentual"] - (2 / 7) * 100) < 1e-4
    assert p0["populacao_em_risco"] == 7
    assert p0["eventos_acumulados"] == 2
    assert p0["censurados_acumulados"] == 0

    p10 = km["pontos_avaliacao"][10]
    # t=10: risco 5, 1 evento -> S=(5/7)*(4/5)=4/7
    assert abs(p10["sobrevivencia"] - 4 / 7) < 1e-6
    assert abs(p10["probabilidade_evento"] - 3 / 7) < 1e-6
    assert p10["populacao_em_risco"] == 5
    assert p10["eventos_acumulados"] == 3

    p20 = km["pontos_avaliacao"][20]
    # t=20: censura em 15 (risco 4->3), evento em 20 -> S=(4/7)*(2/3)=8/21
    assert abs(p20["sobrevivencia"] - 8 / 21) < 1e-6
    assert abs(p20["probabilidade_evento"] - 13 / 21) < 1e-6
    assert abs(p20["probabilidade_evento_percentual"] - (13 / 21) * 100) < 1e-4
    assert p20["populacao_em_risco"] == 3  # tempos >= 20: 20, 25, 30
    assert p20["eventos_acumulados"] == 4
    assert p20["censurados_acumulados"] == 1

    p30 = km["pontos_avaliacao"][30]
    assert abs(p30["probabilidade_evento"] - 13 / 21) < 1e-6
    assert abs(p30["probabilidade_evento_percentual"] - 61.9048) < 1e-4
    assert p30["populacao_em_risco"] == 1  # tempo 30
    assert p30["eventos_acumulados"] == 4
    assert p30["censurados_acumulados"] == 3
    assert p30["ci_evento_inferior"] is not None
    assert p30["ci_evento_superior"] is not None
    assert p30["ci_evento_inferior"] <= p30["probabilidade_evento"] <= p30["ci_evento_superior"]


def test_km_com_censura():
    # 4 clientes: eventos em 10 e 20, censurados em 15 e 25
    tempos = [10, 15, 20, 25]
    eventos = [1, 0, 1, 0]
    km = kaplan_meier_puro(tempos, eventos, tempos_avaliacao=[20])

    assert km["clientes"] == 4
    assert km["eventos"] == 2
    assert km["censurados"] == 2
    # S(20) = (3/4) * (1/2) = 0.375 (evento em 10: 1/4 sai, risco=3; evento em 20: 1/2 sai)
    p20 = km["pontos_avaliacao"][20]
    assert abs(p20["probabilidade_evento"] - 0.625) < 1e-6


def test_km_evento_em_t_zero():
    # Dois clientes com evento no mesmo dia (tempo 0)
    tempos = [0, 0, 10]
    eventos = [1, 1, 0]
    km = kaplan_meier_puro(tempos, eventos, tempos_avaliacao=[0, 10])

    assert km["clientes"] == 3
    assert km["eventos"] == 2
    assert km["eventos_em_t0"] == 2
    # Em t=0: 2 eventos de 3, S(0) = 1/3, probabilidade evento = 2/3
    p0 = km["pontos_avaliacao"][0]
    assert abs(p0["probabilidade_evento"] - (2 / 3)) < 1e-6
    assert abs(p0["probabilidade_evento_percentual"] - (2 / 3) * 100) < 1e-4


def test_km_sem_eventos():
    # Todos censurados
    tempos = [10, 20, 30]
    eventos = [0, 0, 0]
    km = kaplan_meier_puro(tempos, eventos, tempos_avaliacao=[30])

    assert km["clientes"] == 3
    assert km["eventos"] == 0
    assert km["censurados"] == 3
    assert km["eventos_em_t0"] == 0
    p30 = km["pontos_avaliacao"][30]
    assert p30["probabilidade_evento"] == 0.0
    assert p30["populacao_em_risco"] == 1


def test_km_curva_nao_cruza_50():
    # Curva que nunca chega a 0.5 de sobrevivência
    tempos = [10, 20, 30]
    eventos = [1, 0, 0]  # S = 2/3 depois de t=10, nunca cai abaixo de 0.5
    km = kaplan_meier_puro(tempos, eventos, tempos_avaliacao=[30])

    assert km["eventos"] == 1
    assert km["censurados"] == 2
    p30 = km["pontos_avaliacao"][30]
    assert p30["probabilidade_evento"] < 0.5


def test_km_intervalo_confianca_presente():
    tempos = [10, 20, 30, 40, 50]
    eventos = [1, 1, 1, 1, 1]
    km = kaplan_meier_puro(tempos, eventos, tempos_avaliacao=[30])

    p30 = km["pontos_avaliacao"][30]
    assert "ci_evento_inferior" in p30
    assert "ci_evento_superior" in p30
    assert p30["ci_evento_inferior"] is not None
    assert p30["ci_evento_superior"] is not None
    assert p30["ci_evento_inferior"] <= p30["probabilidade_evento"] <= p30["ci_evento_superior"]


def test_km_lista_vazia():
    km = kaplan_meier_puro([], [], tempos_avaliacao=[30])
    assert km["clientes"] == 0
    assert km["eventos"] == 0
    assert km["censurados"] == 0


def test_km_rejeita_nan_em_tempo():
    with pytest.raises(ValueError):
        kaplan_meier_puro([10, math.nan], [1, 0])


def test_montar_tempos_eventos_usa_tempo_de_censura_para_nao_evento():
    df = pd.DataFrame(
        {
            "tempo_ate_segunda_compra_dias": [15.0, None, None],
            "tempo_censura_dias": [100.0, 80.0, 40.0],
            "teve_segunda_compra": [1, 0, 0],
        }
    )
    tempos, eventos = montar_tempos_eventos_km(df)
    assert tempos == [15.0, 80.0, 40.0]
    assert eventos == [1, 0, 0]
    assert not any(pd.isna(t) for t in tempos)


def fatop_km_exemplo():
    return pd.DataFrame(
        {
            "order_id": ["o1", "o2", "o3", "o4", "o5", "o6", "o7"],
            "customer_unique_id": ["antes2017", "a", "a", "b", "c", "d", "d"],
            "order_purchase_timestamp": pd.to_datetime(
                [
                    "2016-12-01",
                    "2017-01-10",
                    "2017-02-10",
                    "2017-03-01",
                    "2017-06-01",
                    "2017-05-01",
                    "2018-09-05",
                ]
            ),
            "order_status": [
                "delivered",
                "delivered",
                "delivered",
                "delivered",
                "canceled",
                "delivered",
                "delivered",
            ],
            "order_delivered_customer_date": pd.to_datetime(
                [
                    "2016-12-10",
                    "2017-01-20",
                    "2017-02-20",
                    "2017-03-10",
                    "2017-06-10",
                    "2017-05-10",
                    "2018-09-10",
                ]
            ),
        }
    )


def test_preparar_dados_km_principal_ignora_pos_observacao_e_pre2017():
    df = preparar_dados_km(fatop_km_exemplo(), modo="principal")
    # População: a e b (primeira compra em 2017); d tem segunda compra após 2018-09-01
    assert set(df["customer_unique_id"]) == {"a", "b", "d"}
    a = df[df["customer_unique_id"] == "a"].iloc[0]
    assert a["teve_segunda_compra"] == 1
    assert a["tempo_ate_segunda_compra_dias"] == 31
    d = df[df["customer_unique_id"] == "d"].iloc[0]
    # segunda compra em 2018-09-05 não é observada dentro de [.., 2018-09-01)
    assert d["teve_segunda_compra"] == 0
    assert pd.isna(d["tempo_ate_segunda_compra_dias"])


def test_preparar_dados_km_delivered_exige_entrega_confirmada():
    df = preparar_dados_km(fatop_km_exemplo(), modo="delivered")
    # d: segunda compra entregue em 2018-09-10 (após fim da observação) -> censurado
    d = df[df["customer_unique_id"] == "d"].iloc[0]
    assert d["teve_segunda_compra"] == 0
    # b: única compra delivered confirmada antes do fim -> censurado
    b = df[df["customer_unique_id"] == "b"].iloc[0]
    assert b["teve_segunda_compra"] == 0
    # a: segunda compra delivered confirmada antes do fim -> evento
    a = df[df["customer_unique_id"] == "a"].iloc[0]
    assert a["teve_segunda_compra"] == 1
    assert a["tempo_ate_segunda_compra_dias"] == 31
