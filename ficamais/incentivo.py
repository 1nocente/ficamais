"""Política de incentivo e desenho de teste A/B (Fase 5 do FicaMais).

Simulação sob premissas explícitas, sem alegação causal: sem
randomização não se estima uplift. O módulo calcula, para cenários
declarados de margem, cupom e efeito relativo assumido, o resultado
esperado de políticas de segmentação e o tamanho de amostra para
detectar o efeito num teste A/B futuro.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import norm


def resultado_esperado_politica(
    p0: np.ndarray,
    valor_condicional: np.ndarray,
    selecionados: np.ndarray,
    margem: float,
    cupom: float,
    uplift_relativo: float,
) -> dict[str, float]:
    """Resultado esperado de ofertar cupom aos selecionados.

    p1 = min(p0 * (1 + uplift_relativo), 1). O cupom só custa se o
    cliente comprar. Incremental = margem sobre a receita adicional
    esperada menos custo esperado do cupom em todas as compras dos
    selecionados (inclusive as que ocorreriam sem oferta).
    """
    p0 = np.asarray(p0, dtype=float)
    valor = np.asarray(valor_condicional, dtype=float)
    sel = np.asarray(selecionados, dtype=bool)
    p1 = np.minimum(p0 * (1.0 + uplift_relativo), 1.0)
    receita_incremental = float(np.sum((p1[sel] - p0[sel]) * valor[sel]))
    custo_cupom = float(np.sum(p1[sel] * cupom))
    lucro_incremental = margem * receita_incremental - custo_cupom
    n = int(sel.sum())
    return {
        "n_ofertados": float(n),
        "compras_incrementais_esperadas": float(np.sum(p1[sel] - p0[sel])),
        "receita_incremental_esperada": receita_incremental,
        "custo_cupom_esperado": custo_cupom,
        "lucro_incremental_esperado": lucro_incremental,
        "lucro_por_ofertado": lucro_incremental / n if n else 0.0,
        "roi_cupom": lucro_incremental / custo_cupom if custo_cupom else 0.0,
    }


def uplift_minimo_viavel(
    p0: np.ndarray,
    valor_condicional: np.ndarray,
    selecionados: np.ndarray,
    margem: float,
    cupom: float,
) -> float:
    """Uplift relativo mínimo para lucro incremental esperado >= 0.

    Resolve margem * u * soma(p0*valor) >= cupom * soma(p0*(1+u)),
    ignorando o teto p1<=1 (válido para p0 pequeno).
    """
    p0 = np.asarray(p0, dtype=float)
    valor = np.asarray(valor_condicional, dtype=float)
    sel = np.asarray(selecionados, dtype=bool)
    base_receita = float(np.sum(p0[sel] * valor[sel]))
    base_compras = float(np.sum(p0[sel]))
    denominador = margem * base_receita - cupom * base_compras
    if denominador <= 0:
        return math.inf
    return cupom * base_compras / denominador


def tamanho_amostra_ab(
    p0: float,
    delta_absoluto: float,
    alpha: float = 0.05,
    poder: float = 0.80,
) -> int:
    """Clientes por braço para detectar delta em taxa de recompra.

    Aproximação normal para duas proporções, teste bilateral.
    """
    p1 = p0 + delta_absoluto
    if not (0 < p0 < 1 and 0 < p1 < 1 and delta_absoluto != 0):
        raise ValueError("p0 e p0+delta devem estar em (0, 1)")
    z_alpha = norm.ppf(1 - alpha / 2)
    z_poder = norm.ppf(poder)
    p_medio = (p0 + p1) / 2
    numerador = (
        z_alpha * math.sqrt(2 * p_medio * (1 - p_medio))
        + z_poder * math.sqrt(p0 * (1 - p0) + p1 * (1 - p1))
    ) ** 2
    return math.ceil(numerador / delta_absoluto**2)


def selecionar_top_fracao(escore: np.ndarray, fracao: float) -> np.ndarray:
    """Máscara dos maiores escores até a fração da população."""
    n = len(escore)
    k = round(fracao * n)
    mascara = np.zeros(n, dtype=bool)
    if k > 0:
        mascara[np.argsort(-np.asarray(escore))[:k]] = True
    return mascara


def grade_sensibilidade(
    p0: np.ndarray,
    valor_condicional: np.ndarray,
    politicas: dict[str, np.ndarray],
    margens: tuple[float, ...] = (0.10, 0.20, 0.30),
    cupons: tuple[float, ...] = (10.0, 20.0, 30.0),
    uplifts: tuple[float, ...] = (0.10, 0.25, 0.50),
) -> pd.DataFrame:
    linhas = []
    for nome, mascara in politicas.items():
        for margem in margens:
            for cupom in cupons:
                minimo = uplift_minimo_viavel(
                    p0, valor_condicional, mascara, margem, cupom
                )
                for uplift in uplifts:
                    resultado = resultado_esperado_politica(
                        p0, valor_condicional, mascara, margem, cupom, uplift
                    )
                    linhas.append(
                        {
                            "politica": nome,
                            "margem": margem,
                            "cupom_reais": cupom,
                            "uplift_relativo_assumido": uplift,
                            "uplift_minimo_viavel": minimo,
                            **resultado,
                        }
                    )
    return pd.DataFrame(linhas)
