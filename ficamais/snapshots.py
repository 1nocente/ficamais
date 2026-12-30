"""Snapshots mensais cliente × corte e desfechos de recompra (Fase 1).

Constrói snapshots point-in-time com história estritamente anterior ao corte
e alvos em janela semiaberta [corte, corte + horizonte), respeitando censura
e maturidade.

Há dois modos de elegibilidade:
- principal: pedido com status diferente de canceled e unavailable.
- delivered (sensibilidade): pedido com status delivered e entrega confirmada
  (order_delivered_customer_date não nula). História exige entrega confirmada
  antes do corte; alvo exige compra em [corte, corte + horizonte) e entrega
  confirmada até corte + horizonte (janela de confirmação explícita).
"""

from __future__ import annotations

import pandas as pd

from .preparacao import STATUS_NAO_ELEGIVEIS

DATA_FIM_OBSERVACAO = pd.Timestamp("2018-09-01")
JANELA_PRINCIPAL_INICIO = pd.Timestamp("2017-01-01")
JANELA_PRINCIPAL_FIM = pd.Timestamp("2018-08-31")
MODOS_ELEGIBILIDADE = ("principal", "delivered")


def cortes_mensais(inicio: str = "2017-02-01", fim: str = "2018-08-01") -> list[pd.Timestamp]:
    """Lista de cortes no primeiro dia de cada mês, inclusive."""
    datas = pd.date_range(start=inicio, end=fim, freq="MS")
    return [pd.Timestamp(d) for d in datas]


def eh_elegivel_principal(status: pd.Series) -> pd.Series:
    """Compra elegível principal: status diferente de canceled e unavailable."""
    return ~status.isin(STATUS_NAO_ELEGIVEIS)


def eh_delivered(status: pd.Series) -> pd.Series:
    """Sensibilidade: somente delivered."""
    return status == "delivered"


def classificar_cliente(
    primeira_compra: pd.Timestamp, historico_antes_2017: bool
) -> str:
    """Classifica cliente como incidente observado ou prevalente.

    - incidente observado: primeira compra elegível observada em
      [2017-01-01, corte) e nenhuma compra elegível antes de 2017-01-01.
    - prevalente: primeira compra elegível observada antes de 2017-01-01
      ou histórico que indique truncamento à esquerda.

    "Incidente observado" não prova primeira compra da vida; apenas a
    primeira observada na janela com histórico anterior disponível limitado.
    """
    if primeira_compra < JANELA_PRINCIPAL_INICIO or historico_antes_2017:
        return "prevalente"
    return "incidente_observado"


def _filtrar_historico(
    fatop: pd.DataFrame,
    corte: pd.Timestamp,
    elegibilidade: str,
) -> pd.DataFrame:
    """Pedidos elegíveis com confirmação estritamente anterior ao corte."""
    historico = fatop[fatop["order_purchase_timestamp"] < corte].copy()
    if elegibilidade == "principal":
        return historico[eh_elegivel_principal(historico["order_status"])].copy()
    if elegibilidade == "delivered":
        entrega = pd.to_datetime(historico["order_delivered_customer_date"], errors="coerce")
        mascara = (
            eh_delivered(historico["order_status"])
            & entrega.notna()
            & (entrega < corte)
        )
        return historico[mascara].copy()
    raise ValueError(f"modo de elegibilidade inválido: {elegibilidade}")


def _filtrar_futuro(
    fatop: pd.DataFrame,
    corte: pd.Timestamp,
    fim_efetivo: pd.Timestamp,
    elegibilidade: str,
) -> pd.DataFrame:
    """Pedidos elegíveis no alvo [corte, fim_efetivo)."""
    futuro = fatop[
        (fatop["order_purchase_timestamp"] >= corte)
        & (fatop["order_purchase_timestamp"] < fim_efetivo)
    ].copy()
    if elegibilidade == "principal":
        return futuro[eh_elegivel_principal(futuro["order_status"])].copy()
    if elegibilidade == "delivered":
        entrega = pd.to_datetime(futuro["order_delivered_customer_date"], errors="coerce")
        mascara = (
            eh_delivered(futuro["order_status"])
            & entrega.notna()
            & (entrega < fim_efetivo)
        )
        return futuro[mascara].copy()
    raise ValueError(f"modo de elegibilidade inválido: {elegibilidade}")


def _adicionar_features_review(
    base: pd.DataFrame,
    fatop: pd.DataFrame,
    historico: pd.DataFrame,
    corte: pd.Timestamp,
) -> None:
    """Features de review point-in-time: apenas review_creation_date < corte."""
    base["qtd_reviews_historico"] = 0
    base["nota_media_historico"] = pd.NA
    if "reviews_detalhe" in fatop.columns:
        # Cada pedido traz lista de (data_review, nota). Expande e filtra < corte.
        rev = historico.loc[
            historico["reviews_detalhe"].notna(),
            ["customer_unique_id", "reviews_detalhe"],
        ].copy()
        if rev.empty:
            base["nota_media_historico"] = base["nota_media_historico"].astype("Float64")
            return
        rev = rev.explode("reviews_detalhe").dropna(subset=["reviews_detalhe"])
        if rev.empty:
            base["nota_media_historico"] = base["nota_media_historico"].astype("Float64")
            return
        detalhes = pd.DataFrame(
            rev["reviews_detalhe"].tolist(), index=rev.index, columns=["data_review", "nota"]
        )
        rev = pd.concat([rev[["customer_unique_id"]], detalhes], axis=1)
        rev["data_review"] = pd.to_datetime(rev["data_review"], errors="coerce")
        rev = rev[rev["data_review"].notna() & (rev["data_review"] < corte)]
        if not rev.empty:
            resumo = (
                rev.groupby("customer_unique_id", as_index=False)
                .agg(
                    qtd_reviews_historico=("nota", "size"),
                    nota_media_historico=("nota", "mean"),
                )
            )
            map_qtd = resumo.set_index("customer_unique_id")["qtd_reviews_historico"]
            map_nota = resumo.set_index("customer_unique_id")["nota_media_historico"]
            base["qtd_reviews_historico"] = (
                base["customer_unique_id"].map(map_qtd).fillna(0).astype(int)
            )
            base["nota_media_historico"] = base["customer_unique_id"].map(map_nota).astype(
                "Float64"
            )
            base.loc[base["qtd_reviews_historico"] == 0, "nota_media_historico"] = pd.NA
        else:
            base["nota_media_historico"] = base["nota_media_historico"].astype("Float64")
        return

    # Fallback para fatos sintéticos sem reviews_detalhe
    if "qtd_reviews" in fatop.columns and "primeira_review_criacao" in fatop.columns:
        reviews_hist = historico[
            historico["primeira_review_criacao"].notna()
            & (historico["primeira_review_criacao"] < corte)
        ].copy()
        if not reviews_hist.empty:
            resumo_rev = (
                reviews_hist.groupby("customer_unique_id", as_index=False)
                .agg(
                    qtd_reviews_historico=("qtd_reviews", "size"),
                    nota_media_historico=("nota_media", "mean"),
                )
            )
            map_qtd = resumo_rev.set_index("customer_unique_id")["qtd_reviews_historico"]
            map_nota = resumo_rev.set_index("customer_unique_id")["nota_media_historico"]
            base["qtd_reviews_historico"] = (
                base["customer_unique_id"].map(map_qtd).fillna(0).astype(int)
            )
            base["nota_media_historico"] = base["customer_unique_id"].map(map_nota).astype(
                "Float64"
            )
            base.loc[base["qtd_reviews_historico"] == 0, "nota_media_historico"] = pd.NA
        else:
            base["nota_media_historico"] = base["nota_media_historico"].astype("Float64")


def _adicionar_features_entrega(
    base: pd.DataFrame,
    fatop: pd.DataFrame,
    corte: pd.Timestamp,
) -> None:
    """Atraso realizado apenas para pedidos entregues antes do corte."""
    base["atraso_medio_dias"] = pd.NA
    base["entrega_no_prazo_media"] = pd.NA
    if (
        "order_delivered_customer_date" not in fatop.columns
        or "order_estimated_delivery_date" not in fatop.columns
    ):
        base["atraso_medio_dias"] = base["atraso_medio_dias"].astype("Float64")
        base["entrega_no_prazo_media"] = base["entrega_no_prazo_media"].astype("Float64")
        return

    entregues = fatop[
        eh_delivered(fatop["order_status"])
        & (fatop["order_purchase_timestamp"] < corte)
        & fatop["order_delivered_customer_date"].notna()
        & (fatop["order_delivered_customer_date"] < corte)
        & fatop["order_estimated_delivery_date"].notna()
    ].copy()
    if not entregues.empty:
        entregues["atraso_dias"] = (
            entregues["order_delivered_customer_date"]
            - entregues["order_estimated_delivery_date"]
        ).dt.days
        entregues["no_prazo"] = entregues["atraso_dias"] <= 0
        resumo_ent = (
            entregues.groupby("customer_unique_id", as_index=False)
            .agg(
                atraso_medio=("atraso_dias", "mean"),
                no_prazo_media=("no_prazo", "mean"),
            )
        )
        map_atraso = resumo_ent.set_index("customer_unique_id")["atraso_medio"]
        map_noprazo = resumo_ent.set_index("customer_unique_id")["no_prazo_media"]
        base["atraso_medio_dias"] = base["customer_unique_id"].map(map_atraso).astype(
            "Float64"
        )
        base["entrega_no_prazo_media"] = base["customer_unique_id"].map(map_noprazo).astype(
            "Float64"
        )
    else:
        base["atraso_medio_dias"] = base["atraso_medio_dias"].astype("Float64")
        base["entrega_no_prazo_media"] = base["entrega_no_prazo_media"].astype("Float64")


def construir_snapshot(
    fatop: pd.DataFrame,
    data_corte: pd.Timestamp,
    horizonte_dias: int,
    elegibilidade: str = "principal",
) -> pd.DataFrame:
    """Constrói um snapshot cliente × corte com desfecho e censura.

    História estritamente anterior ao corte (compra < corte).
    Alvo em [corte, corte + horizonte), limitado a DATA_FIM_OBSERVACAO.
    Desfecho maduro somente se corte + horizonte <= 2018-09-01.
    """
    if elegibilidade not in MODOS_ELEGIBILIDADE:
        raise ValueError(f"modo de elegibilidade inválido: {elegibilidade}")

    corte = pd.Timestamp(data_corte)
    fim_janela = corte + pd.Timedelta(days=horizonte_dias)
    fim_efetivo = min(fim_janela, DATA_FIM_OBSERVACAO)
    janela_completa = fim_janela <= DATA_FIM_OBSERVACAO

    historico = _filtrar_historico(fatop, corte, elegibilidade)
    futuro = _filtrar_futuro(fatop, corte, fim_efetivo, elegibilidade)

    if historico.empty:
        return pd.DataFrame()

    base = (
        historico.groupby("customer_unique_id", as_index=False)
        .agg(
            primeira_compra=("order_purchase_timestamp", "min"),
            ultima_compra=("order_purchase_timestamp", "max"),
            pedidos_historico=("order_id", "size"),
            valor_mercadorias_historico=("valor_mercadorias", "sum"),
            valor_frete_historico=("valor_frete", "sum"),
            valor_pago_historico=("valor_pago", "sum"),
            pedidos_entregues_historico=("eh_delivered", "sum"),
        )
    )

    base["data_corte"] = corte
    base["janela_completa"] = janela_completa
    base["recencia_dias"] = (corte - base["ultima_compra"]).dt.days
    base["tenure_dias"] = (corte - base["primeira_compra"]).dt.days
    base["ticket_medio_mercadoria"] = (
        base["valor_mercadorias_historico"] / base["pedidos_historico"]
    )
    base["frete_medio"] = base["valor_frete_historico"] / base["pedidos_historico"]

    # Classificação incidente vs prevalente
    historico_antes_2017 = (
        historico["order_purchase_timestamp"] < JANELA_PRINCIPAL_INICIO
    ).groupby(historico["customer_unique_id"]).any()
    base["tem_historico_antes_2017"] = (
        base["customer_unique_id"].map(historico_antes_2017).fillna(False)
    )
    base["grupo_cliente"] = base.apply(
        lambda r: classificar_cliente(r["primeira_compra"], r["tem_historico_antes_2017"]),
        axis=1,
    )

    # Compra única vs já recorrente até o corte
    base["compra_unica_ate_corte"] = base["pedidos_historico"] == 1
    base["ja_recorrente_ate_corte"] = base["pedidos_historico"] >= 2

    # Desfecho futuro
    if futuro.empty:
        base["compras_futuras"] = 0
        base["primeira_recompra"] = pd.NaT
    else:
        resumo_futuro = (
            futuro.groupby("customer_unique_id", as_index=False)
            .agg(
                compras_futuras=("order_id", "size"),
                primeira_recompra=("order_purchase_timestamp", "min"),
            )
        )
        base = base.merge(resumo_futuro, on="customer_unique_id", how="left")
        base["compras_futuras"] = base["compras_futuras"].fillna(0).astype(int)

    base["recomprou"] = base["compras_futuras"] > 0
    base["censurado"] = (not janela_completa) & (~base["recomprou"])
    base["rotulo_recompra"] = pd.NA
    base.loc[base["recomprou"], "rotulo_recompra"] = 1
    base.loc[(~base["recomprou"]) & janela_completa, "rotulo_recompra"] = 0
    base["tempo_ate_recompra_dias"] = (
        base["primeira_recompra"] - corte
    ).dt.days

    _adicionar_features_review(base, fatop, historico, corte)
    _adicionar_features_entrega(base, fatop, corte)

    return base.sort_values("customer_unique_id").reset_index(drop=True)


def construir_todos_snapshots(
    fatop: pd.DataFrame,
    horizontes: list[int] | None = None,
    elegibilidade: str = "principal",
) -> dict[tuple[pd.Timestamp, int], pd.DataFrame]:
    """Constrói snapshots para todos os cortes e horizontes."""
    if horizontes is None:
        horizontes = [90, 180]
    cortes = cortes_mensais()
    resultados = {}
    for corte in cortes:
        for h in horizontes:
            resultados[(corte, h)] = construir_snapshot(
                fatop, corte, h, elegibilidade=elegibilidade
            )
    return resultados
