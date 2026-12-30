"""Testes para baselines (intervalo de Wilson, taxa de recompra) sem data/raw/."""

import pandas as pd

from ficamais.baselines import baseline_rfm_simples, intervalo_wilson, taxa_recompra


def test_intervalo_wilson_exemplo_calculado_a_mao():
    # 3 positivos de 10, Wilson 95% com z=1.95996: [0.10779, 0.60322]
    li, ls = intervalo_wilson(3, 10)
    assert li is not None
    assert ls is not None
    assert abs(li - 0.10779126740630104) < 1e-9
    assert abs(ls - 0.6032218525388545) < 1e-9


def test_intervalo_wilson_zero_positivos():
    li, ls = intervalo_wilson(0, 50)
    assert li == 0.0
    assert ls is not None and ls > 0


def test_intervalo_wilson_todos_positivos():
    li, ls = intervalo_wilson(50, 50)
    assert li is not None and li < 1
    assert ls == 1.0


def test_intervalo_wilson_total_zero():
    li, ls = intervalo_wilson(0, 0)
    assert li is None
    assert ls is None


def test_taxa_recompra_numerador_denominador():
    df = pd.DataFrame(
        {
            "customer_unique_id": ["a", "b", "c", "d", "e"],
            "rotulo_recompra": [1, 0, 1, pd.NA, pd.NA],
            "censurado": [False, False, False, True, True],
            "recencia_dias": [10, 20, 30, 40, 50],
            "pedidos_historico": [1, 2, 1, 3, 1],
            "grupo_cliente": ["incidente_observado"] * 5,
            "compra_unica_ate_corte": [True, False, True, False, True],
        }
    )
    t = taxa_recompra(df)

    assert t["clientes_totais"] == 5
    assert t["clientes_maduros"] == 3
    assert t["positivos"] == 2
    assert t["censurados"] == 2
    assert abs(t["taxa"] - 2 / 3) < 1e-6
    assert t["wilson_inferior"] is not None
    assert t["wilson_superior"] is not None


def test_taxa_recompra_sem_maduros():
    df = pd.DataFrame(
        {
            "customer_unique_id": ["a", "b"],
            "rotulo_recompra": [pd.NA, pd.NA],
            "censurado": [True, True],
            "recencia_dias": [10, 20],
            "pedidos_historico": [1, 1],
            "grupo_cliente": ["incidente_observado"] * 2,
            "compra_unica_ate_corte": [True, True],
        }
    )
    t = taxa_recompra(df)
    assert t["clientes_maduros"] == 0
    assert t["positivos"] == 0
    assert t["taxa"] is None
    assert t["wilson_inferior"] is None


def test_taxa_recompra_exclui_janela_incompleta_do_denominador():
    df = pd.DataFrame(
        {
            "customer_unique_id": ["a", "b", "c", "d"],
            "rotulo_recompra": [1, 0, 1, pd.NA],  # c é positivo em janela incompleta
            "censurado": [False, False, False, True],
            "janela_completa": [True, True, False, False],
            "recencia_dias": [10, 20, 30, 40],
            "pedidos_historico": [1, 1, 1, 1],
            "grupo_cliente": ["incidente_observado"] * 4,
            "compra_unica_ate_corte": [True] * 4,
        }
    )
    t = taxa_recompra(df)
    assert t["clientes_totais"] == 4
    assert t["clientes_maduros"] == 2
    assert t["positivos"] == 1
    assert abs(t["taxa"] - 0.5) < 1e-9
    assert t["clientes_janela_incompleta"] == 2
    assert t["positivos_janela_incompleta"] == 1


def test_baseline_rfm_simples_regras_pre_declaradas():
    df = pd.DataFrame(
        {
            "customer_unique_id": ["a", "b", "c", "d", "e", "f"],
            "recencia_dias": [10, 50, 200, 400, 200, 20],
            "pedidos_historico": [3, 1, 1, 1, 2, 1],
            "rotulo_recompra": [1, 0, 1, pd.NA, 0, 0],
            "censurado": [False, False, False, True, False, False],
        }
    )
    resultado = baseline_rfm_simples(df)

    assert set(resultado.keys()) == {"alto_valor", "medio", "baixo", "frio"}

    # a: recência 10, freq 3 -> alto_valor
    assert resultado["alto_valor"]["tamanho_segmento"] == 1
    # d: recência 400 -> frio
    assert resultado["frio"]["tamanho_segmento"] == 1
    # b, e e f -> medio (b/f recência <= 90; e freq >= 2)
    assert resultado["medio"]["tamanho_segmento"] == 3
    # c -> baixo (recência > 90 e freq 1)
    assert resultado["baixo"]["tamanho_segmento"] == 1

    # Suporte explícito e incerteza em todos os segmentos
    for t in resultado.values():
        assert "tamanho_segmento" in t
        assert "clientes_maduros" in t
        assert "taxa" in t
        assert "wilson_inferior" in t
        assert "wilson_superior" in t
