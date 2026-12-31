"""Testes da Fase 5: economia do cupom, uplift mínimo e amostra A/B."""

import math

import numpy as np

from ficamais.incentivo import (
    resultado_esperado_politica,
    tamanho_amostra_ab,
    uplift_minimo_viavel,
)


def test_resultado_sem_uplift_e_negativo():
    """Economia sem uplift: o custo do cupom deve gerar prejuízo."""
    p0 = np.array([0.10, 0.10])
    valor = np.array([100.0, 100.0])
    sel = np.array([True, False])
    r = resultado_esperado_politica(p0, valor, sel, 0.20, 20.0, 0.0)
    assert r["receita_incremental_esperada"] == 0.0
    assert r["custo_cupom_esperado"] == 2.0  # 0.10 * 20.0
    assert r["lucro_incremental_esperado"] == -2.0


def test_uplift_minimo_zera_lucro():
    """Uplift mínimo zerando lucro: o lucro incremental deve ser ~0."""
    p0 = np.array([0.02, 0.05, 0.01])
    valor = np.array([150.0, 200.0, 100.0])
    sel = np.array([True, True, True])
    minimo = uplift_minimo_viavel(p0, valor, sel, 0.20, 20.0)
    assert math.isfinite(minimo) and minimo > 0
    r = resultado_esperado_politica(p0, valor, sel, 0.20, 20.0, minimo)
    assert abs(r["lucro_incremental_esperado"]) < 1e-6


def test_tamanho_amostra_coerencia():
    """Tamanho de amostra: deve crescer quando o efeito a detectar (delta) diminui."""
    n_grande = tamanho_amostra_ab(0.0118, 0.001)
    n_pequeno = tamanho_amostra_ab(0.0118, 0.003)
    assert n_grande > n_pequeno
    assert n_pequeno > 1000
    # Caso extremo p1 > 1 ou p1 < 0 deve falhar
    try:
        tamanho_amostra_ab(0.9, 0.2)
        assert False, "Deveria falhar para p1 > 1"
    except ValueError:
        pass
