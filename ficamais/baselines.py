"""Baselines simples de recompra para a Fase 1.

Calcula taxas usando apenas snapshots maduros para rótulos binários.
Nenhum modelo supervisionado é treinado nesta fase.
"""

from __future__ import annotations

import math
from statistics import NormalDist

import pandas as pd


def intervalo_wilson(positivos: int, total: int, confianca: float = 0.95) -> tuple[float, float]:
    """Intervalo de Wilson para proporção binomial.

    Retorna (limite_inferior, limite_superior). Se total == 0, retorna (None, None).
    """
    if total == 0:
        return (None, None)
    z = NormalDist().inv_cdf((1 + confianca) / 2)
    p = positivos / total
    denominador = 1 + z**2 / total
    centro = (p + z**2 / (2 * total)) / denominador
    margem = (
        z
        / denominador
        * math.sqrt(p * (1 - p) / total + z**2 / (4 * total**2))
    )
    return (max(0.0, centro - margem), min(1.0, centro + margem))


def taxa_recompra(snapshot: pd.DataFrame) -> dict:
    """Taxa bruta de recompra com denominador maduro, positivos e Wilson.

    Se a coluna janela_completa existir, o denominador e o numerador da taxa
    usam somente coortes com acompanhamento completo (corte + horizonte <= fim
    da observação). Positivos observados em janela incompleta são reportados
    à parte e não entram na taxa de horizonte fixo.
    """
    if "janela_completa" in snapshot.columns:
        janela_ok = snapshot["janela_completa"].fillna(False).astype(bool)
    else:
        janela_ok = pd.Series(True, index=snapshot.index)

    coorte_completa = snapshot[janela_ok]
    maduros = coorte_completa[coorte_completa["rotulo_recompra"].notna()].copy()
    total_maduros = len(maduros)
    positivos = int(maduros["rotulo_recompra"].sum())
    censurados = int((~snapshot["rotulo_recompra"].notna()).sum())
    incompletos = snapshot[~janela_ok]
    positivos_incompletos = int(incompletos["rotulo_recompra"].fillna(0).sum())
    taxa = positivos / total_maduros if total_maduros > 0 else None
    li, ls = intervalo_wilson(positivos, total_maduros) if total_maduros > 0 else (None, None)
    clientes_unicos = (
        int(snapshot["customer_unique_id"].nunique())
        if "customer_unique_id" in snapshot.columns
        else None
    )
    return {
        "unidade_observacao": "cliente_corte",
        "clientes_totais": len(snapshot),
        "clientes_unicos": clientes_unicos,
        "clientes_maduros": total_maduros,
        "positivos": positivos,
        "censurados": censurados,
        "clientes_janela_incompleta": len(incompletos),
        "positivos_janela_incompleta": positivos_incompletos,
        "taxa": round(taxa, 6) if taxa is not None else None,
        "taxa_percentual": round(taxa * 100, 4) if taxa is not None else None,
        "wilson_inferior": round(li, 6) if li is not None else None,
        "wilson_superior": round(ls, 6) if ls is not None else None,
    }


def baselines_por_segmento(
    snapshots_por_corte: dict[tuple[pd.Timestamp, int], pd.DataFrame],
    horizonte_dias: int,
) -> dict:
    """Calcula baselines agregados por segmento para um horizonte."""
    resultados = {}

    # Coletar todos os snapshots do horizonte
    todos = []
    for (corte, h), df in snapshots_por_corte.items():
        if h == horizonte_dias:
            df_copia = df.copy()
            df_copia["data_corte"] = corte
            todos.append(df_copia)
    if not todos:
        return {}
    base = pd.concat(todos, ignore_index=True)

    # Taxa global
    resultados["global"] = taxa_recompra(base)

    # Taxa por incidente/prevalente
    resultados["por_grupo"] = {}
    for grupo in ["incidente_observado", "prevalente"]:
        sub = base[base["grupo_cliente"] == grupo]
        resultados["por_grupo"][grupo] = taxa_recompra(sub)

    # Taxa por compra única vs recorrente
    resultados["por_compra_unica"] = {}
    for eh_unica in [True, False]:
        chave = "compra_unica" if eh_unica else "recorrente"
        sub = base[base["compra_unica_ate_corte"] == eh_unica]
        resultados["por_compra_unica"][chave] = taxa_recompra(sub)

    # Taxa por faixas de recência
    def faixa_recencia(dias: int) -> str:
        if dias <= 30:
            return "0-30"
        if dias <= 90:
            return "31-90"
        if dias <= 180:
            return "91-180"
        if dias <= 365:
            return "181-365"
        return ">365"

    base["faixa_recencia"] = base["recencia_dias"].apply(faixa_recencia)
    resultados["por_recencia"] = {}
    for faixa in ["0-30", "31-90", "91-180", "181-365", ">365"]:
        sub = base[base["faixa_recencia"] == faixa]
        resultados["por_recencia"][faixa] = taxa_recompra(sub)

    # Taxa por frequência histórica
    def faixa_frequencia(n: int) -> str:
        if n == 1:
            return "1"
        if n == 2:
            return "2"
        return "3+"

    base["faixa_frequencia"] = base["pedidos_historico"].apply(faixa_frequencia)
    resultados["por_frequencia"] = {}
    for faixa in ["1", "2", "3+"]:
        sub = base[base["faixa_frequencia"] == faixa]
        resultados["por_frequencia"][faixa] = taxa_recompra(sub)

    return resultados


def classificar_segmento_rfm(df: pd.DataFrame) -> pd.Series:
    """Classifica cliente × corte em segmentos RFM com regras pré-declaradas.

    Regras (definidas antes de olhar o desfecho, não otimizadas por taxa):
    - alto_valor: recência <= 30 e frequência histórica >= 2
    - frio: recência > 365 (independentemente da frequência)
    - medio: recência <= 90 ou frequência >= 2 (os remanescentes)
    - baixo: recência > 90 e frequência == 1 (os remanescentes)

    A ordem de avaliação é alto_valor -> frio -> medio -> baixo. Assim, um
    cliente com recência <= 30 e frequência == 1 cai em medio; um cliente com
    recência > 365 e frequência >= 2 cai em frio.
    """
    return df.apply(
        lambda r: (
            "alto_valor"
            if r["recencia_dias"] <= 30 and r["pedidos_historico"] >= 2
            else "frio"
            if r["recencia_dias"] > 365
            else "medio"
            if r["recencia_dias"] <= 90 or r["pedidos_historico"] >= 2
            else "baixo"
        ),
        axis=1,
    )


def baseline_rfm_simples(snapshot: pd.DataFrame) -> dict:
    """Baseline RFM simples com regras pré-declaradas.

    Regras em classificar_segmento_rfm; suporte de cada segmento é explícito.
    Segmento pequeno é sinalizado, não escondido.
    """
    df = snapshot.copy()
    df["faixa_recencia"] = df["recencia_dias"].apply(
        lambda d: "0-30" if d <= 30 else ("31-90" if d <= 90 else ("91-365" if d <= 365 else ">365"))
    )
    df["segmento_rfm"] = classificar_segmento_rfm(df)

    resultado = {}
    for seg in ["alto_valor", "medio", "baixo", "frio"]:
        sub = df[df["segmento_rfm"] == seg]
        t = taxa_recompra(sub)
        t["tamanho_segmento"] = len(sub)
        t["pct_populacao"] = round(len(sub) / len(df) * 100, 2) if len(df) > 0 else 0.0
        resultado[seg] = t

    return resultado


def baselines_delivered(
    snapshots_delivered_por_corte: dict[tuple[pd.Timestamp, int], pd.DataFrame],
    horizonte_dias: int,
) -> dict:
    """Sensibilidade delivered: baselines calculados sobre snapshots delivered.

    Deve receber snapshots construídos com elegibilidade='delivered' (história e
    alvo com status delivered e entrega confirmada). Não reutiliza o alvo principal.
    """
    return baselines_por_segmento(snapshots_delivered_por_corte, horizonte_dias)
