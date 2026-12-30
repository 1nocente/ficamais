"""Kaplan-Meier puro (sem dependências externas) para a Fase 1.

Estimador de sobrevivência para tempo até a segunda compra elegível.
Implementação com função pura, testável sem CSV real.

Convenções:
- Tempo em dias; t=0 é permitido (segunda compra no mesmo dia).
- S(t) = P(T > t), produto de (1 - d/n) nos tempos de evento <= t.
- Probabilidade acumulada de evento até t = 1 - S(t).
- Censura à direita: quem é censurado em t permanece em risco em t
  (entra em n_risco_antes) e sai depois de t.
"""

from __future__ import annotations

import math

import pandas as pd

from .snapshots import (
    DATA_FIM_OBSERVACAO,
    JANELA_PRINCIPAL_INICIO,
    eh_delivered,
    eh_elegivel_principal,
)


def _intervalo_log_log(
    s_t: float, var_t: float, z: float = 1.96
) -> tuple[float | None, float | None, float | None, float | None]:
    """IC 95% para S e para 1-S usando Greenwood + transformação log-log."""
    if s_t >= 1.0:
        # Sem eventos até t: sobrevivência = 1 e evento = 0
        return (1.0, 1.0, 0.0, 0.0)
    if s_t <= 0.0:
        return (0.0, 0.0, 1.0, 1.0)
    try:
        theta = math.log(-math.log(s_t))
        var_theta = var_t / (s_t**2 * (math.log(s_t)) ** 2)
        if var_theta < 0 or not math.isfinite(var_theta):
            raise ValueError("variancia invalida")
        se_theta = math.sqrt(var_theta)
        theta_li = theta - z * se_theta
        theta_ls = theta + z * se_theta
        ci_s_inferior = math.exp(-math.exp(theta_ls))
        ci_s_superior = math.exp(-math.exp(theta_li))
        ci_evento_inferior = 1 - ci_s_superior
        ci_evento_superior = 1 - ci_s_inferior
        return (ci_s_inferior, ci_s_superior, ci_evento_inferior, ci_evento_superior)
    except (ValueError, OverflowError):
        return (None, None, None, None)


def kaplan_meier_puro(
    tempos: list[float],
    eventos: list[int],
    tempos_avaliacao: list[float] | None = None,
) -> dict:
    """Estimador de Kaplan-Meier.

    Parâmetros
    ----------
    tempos : lista de tempos observados (dias), sem NaN
    eventos : lista de 1 (evento observado) ou 0 (censurado)
    tempos_avaliacao : tempos em que reportar a probabilidade de sobrevivência

    Retorna dicionário com curva KM, população em risco, eventos, censurados
    e intervalos de confiança (Greenwood com transformação log-log).
    """
    if len(tempos) != len(eventos):
        raise ValueError("tempos e eventos devem ter o mesmo comprimento")

    tempos_limpos: list[float] = []
    eventos_limpos: list[int] = []
    for t, e in zip(tempos, eventos):
        if t is None or (isinstance(t, float) and math.isnan(t)) or pd.isna(t):
            raise ValueError("tempos não podem conter NaN")
        if e not in (0, 1):
            raise ValueError("eventos devem ser 0 ou 1")
        tempos_limpos.append(float(t))
        eventos_limpos.append(int(e))

    n = len(tempos_limpos)
    if n == 0:
        return {
            "clientes": 0,
            "eventos": 0,
            "censurados": 0,
            "eventos_em_t0": 0,
            "censurados_em_t0": 0,
            "curva": [],
            "pontos_avaliacao": {},
        }

    # Ordenar por tempo; eventos antes de censura no mesmo tempo (convencional)
    dados = sorted(zip(tempos_limpos, eventos_limpos), key=lambda x: (x[0], -x[1]))
    tempos_ordenados = [d[0] for d in dados]
    eventos_ordenados = [d[1] for d in dados]
    todos_tempos = sorted(set(tempos_ordenados))

    curva = []
    n_risco = n
    sobrevivencia = 1.0
    variancia_acumulada = 0.0
    eventos_acumulados = 0
    censurados_acumulados = 0

    idx = 0
    for t_atual in todos_tempos:
        n_evento_t = 0
        n_censura_t = 0
        while idx < n and tempos_ordenados[idx] == t_atual:
            if eventos_ordenados[idx] == 1:
                n_evento_t += 1
            else:
                n_censura_t += 1
            idx += 1

        # Passo KM só se houver evento neste tempo
        if n_evento_t > 0 and n_risco > 0:
            sobrevivencia *= (n_risco - n_evento_t) / n_risco
            # Greenwood: var(S) = S^2 * sum(d / (n*(n-d)))
            if n_risco - n_evento_t > 0:
                variancia_acumulada += n_evento_t / (n_risco * (n_risco - n_evento_t))

            eventos_acumulados += n_evento_t
            censurados_acumulados += n_censura_t
            curva.append(
                {
                    "tempo": t_atual,
                    "n_risco_antes": n_risco,
                    "eventos": n_evento_t,
                    "censurados": n_censura_t,
                    "eventos_acumulados": eventos_acumulados,
                    "censurados_acumulados": censurados_acumulados,
                    "sobrevivencia": sobrevivencia,
                    "variancia": sobrevivencia**2 * variancia_acumulada,
                }
            )
        else:
            censurados_acumulados += n_censura_t

        # Remover do risco quem saiu (evento + censura) neste tempo
        n_risco -= n_evento_t + n_censura_t

    total_eventos = sum(eventos_limpos)
    total_censurados = n - total_eventos
    eventos_t0 = sum(1 for t, e in zip(tempos_limpos, eventos_limpos) if t == 0 and e == 1)
    censurados_t0 = sum(1 for t, e in zip(tempos_limpos, eventos_limpos) if t == 0 and e == 0)

    resultado = {
        "clientes": n,
        "eventos": total_eventos,
        "censurados": total_censurados,
        "eventos_em_t0": eventos_t0,
        "censurados_em_t0": censurados_t0,
        "curva": curva,
    }

    # Probabilidades em tempos de avaliação (sobrevivência = P(T > t))
    # Probabilidade de evento até t = 1 - S(t)
    if tempos_avaliacao is None:
        tempos_avaliacao = [30, 90, 180, 365]

    pontos = {}
    for t_av in tempos_avaliacao:
        # S(t_av): último ponto da curva com tempo <= t_av
        s_t = 1.0
        var_t = 0.0
        for ponto in curva:
            if ponto["tempo"] <= t_av:
                s_t = ponto["sobrevivencia"]
                var_t = ponto["variancia"]
            else:
                break
        prob_evento = 1 - s_t
        ci_s_inf, ci_s_sup, ci_evento_inferior, ci_evento_superior = _intervalo_log_log(
            s_t, var_t
        )
        populacao_em_risco = sum(1 for t in tempos_limpos if t >= t_av)
        eventos_ate_t = sum(
            1 for t, e in zip(tempos_limpos, eventos_limpos) if t <= t_av and e == 1
        )
        censurados_ate_t = sum(
            1 for t, e in zip(tempos_limpos, eventos_limpos) if t <= t_av and e == 0
        )
        pontos[t_av] = {
            "tempo_dias": t_av,
            "populacao_em_risco": populacao_em_risco,
            "eventos_acumulados": eventos_ate_t,
            "censurados_acumulados": censurados_ate_t,
            "sobrevivencia": round(s_t, 6),
            "probabilidade_evento": round(prob_evento, 6),
            "probabilidade_evento_percentual": round(prob_evento * 100, 4),
            "ci_sobrevivencia_inferior": (
                round(ci_s_inf, 6) if ci_s_inf is not None else None
            ),
            "ci_sobrevivencia_superior": (
                round(ci_s_sup, 6) if ci_s_sup is not None else None
            ),
            "ci_evento_inferior": (
                round(ci_evento_inferior, 6) if ci_evento_inferior is not None else None
            ),
            "ci_evento_superior": (
                round(ci_evento_superior, 6) if ci_evento_superior is not None else None
            ),
            "probabilidade_evento_percentual_inferior": (
                round(ci_evento_inferior * 100, 4)
                if ci_evento_inferior is not None
                else None
            ),
            "probabilidade_evento_percentual_superior": (
                round(ci_evento_superior * 100, 4)
                if ci_evento_superior is not None
                else None
            ),
        }
    resultado["pontos_avaliacao"] = pontos

    return resultado


def montar_tempos_eventos_km(
    df_clientes: pd.DataFrame,
    coluna_tempo_evento: str = "tempo_ate_segunda_compra_dias",
    coluna_evento: str = "teve_segunda_compra",
    coluna_censura: str = "tempo_censura_dias",
) -> tuple[list[float], list[int]]:
    """Monta listas de tempos e eventos para o KM.

    Para quem teve evento usa o tempo até a segunda compra; para quem não
    teve usa o tempo de censura. Garante que nenhum tempo fique NaN.
    """
    tempos: list[float] = []
    eventos: list[int] = []
    for _, linha in df_clientes.iterrows():
        if int(linha[coluna_evento]) == 1:
            tempo = linha[coluna_tempo_evento]
            evento = 1
        else:
            tempo = linha[coluna_censura]
            evento = 0
        if pd.isna(tempo):
            raise ValueError("tempo NaN ao montar entradas do Kaplan-Meier")
        tempos.append(float(tempo))
        eventos.append(evento)
    return tempos, eventos


def km_de_pedidos_por_cliente(
    df_clientes: pd.DataFrame,
    coluna_cliente: str = "customer_unique_id",
    coluna_tempo_evento: str = "tempo_ate_segunda_compra_dias",
    coluna_evento: str = "teve_segunda_compra",
    coluna_censura: str = "tempo_censura_dias",
) -> dict:
    """Constrói entradas KM a partir de um dataframe de clientes e roda KM.

    Para cada cliente:
    - se teve segundo evento: tempo = tempo_ate_segunda_compra_dias, evento = 1
    - se não teve: tempo = tempo_censura_dias, evento = 0
    """
    tempos, eventos = montar_tempos_eventos_km(
        df_clientes,
        coluna_tempo_evento=coluna_tempo_evento,
        coluna_evento=coluna_evento,
        coluna_censura=coluna_censura,
    )
    return kaplan_meier_puro(tempos, eventos)


def preparar_dados_km(
    fatop: pd.DataFrame,
    modo: str = "principal",
) -> pd.DataFrame:
    """Prepara dados para Kaplan-Meier: clientes incidentes observados.

    População: clientes incidentes observados cuja primeira compra elegível
    ocorreu em [2017-01-01, 2018-09-01).
    Evento: segunda compra elegível observada antes de 2018-09-01.
    Tempo: dias da primeira até a segunda compra.
    Censura: 2018-09-01 - data da primeira compra, para quem não teve segunda.

    modo='principal': compra elegível = status != canceled/unavailable.
    modo='delivered' (sensibilidade): compra elegível = status delivered com
    order_delivered_customer_date não nula e anterior a 2018-09-01 (entrega
    confirmada dentro da janela de observação).
    """
    if modo not in ("principal", "delivered"):
        raise ValueError(f"modo inválido: {modo}")

    if modo == "principal":
        mascara = eh_elegivel_principal(fatop["order_status"])
    else:
        entrega = pd.to_datetime(fatop["order_delivered_customer_date"], errors="coerce")
        mascara = (
            eh_delivered(fatop["order_status"])
            & entrega.notna()
            & (entrega < DATA_FIM_OBSERVACAO)
        )

    elegiveis = fatop[mascara].copy()
    # Não usar compras após o fim da observação (2018-09-01)
    elegiveis = elegiveis[
        elegiveis["order_purchase_timestamp"] < DATA_FIM_OBSERVACAO
    ].copy()
    elegiveis = elegiveis.sort_values(
        ["customer_unique_id", "order_purchase_timestamp", "order_id"]
    )

    primeira = (
        elegiveis.groupby("customer_unique_id", as_index=False)
        .agg(
            primeira_compra=("order_purchase_timestamp", "min"),
            n_pedidos=("order_id", "size"),
        )
    )
    primeira = primeira[
        (primeira["primeira_compra"] >= JANELA_PRINCIPAL_INICIO)
        & (primeira["primeira_compra"] < DATA_FIM_OBSERVACAO)
    ].copy()

    elegiveis["ordem_compra"] = elegiveis.groupby("customer_unique_id").cumcount() + 1
    segundas = elegiveis[elegiveis["ordem_compra"] == 2][
        ["customer_unique_id", "order_purchase_timestamp"]
    ].rename(columns={"order_purchase_timestamp": "segunda_compra"})

    df_km = primeira.merge(segundas, on="customer_unique_id", how="left")
    df_km["teve_segunda_compra"] = df_km["segunda_compra"].notna().astype(int)
    df_km["tempo_ate_segunda_compra_dias"] = (
        df_km["segunda_compra"] - df_km["primeira_compra"]
    ).dt.days
    df_km["tempo_censura_dias"] = (
        DATA_FIM_OBSERVACAO - df_km["primeira_compra"]
    ).dt.days

    # Eventos após o fim da observação não são eventos observados
    tardios = df_km["segunda_compra"] >= DATA_FIM_OBSERVACAO
    if tardios.any():
        df_km.loc[tardios, "teve_segunda_compra"] = 0
        df_km.loc[tardios, "tempo_ate_segunda_compra_dias"] = None
        df_km.loc[tardios, "segunda_compra"] = pd.NaT

    return df_km
