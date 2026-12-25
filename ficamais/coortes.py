import pandas as pd

COLUNAS_PEDIDOS = ("customer_unique_id", "data_compra", "valor")


def preparar_pedidos(pedidos: pd.DataFrame) -> pd.DataFrame:
    faltantes = [coluna for coluna in COLUNAS_PEDIDOS if coluna not in pedidos.columns]
    if faltantes:
        raise ValueError(f"pedidos: colunas faltantes: {', '.join(faltantes)}")
    df = pedidos.loc[:, list(COLUNAS_PEDIDOS)].copy()
    df["data_compra"] = pd.to_datetime(df["data_compra"], errors="raise")
    df["valor"] = pd.to_numeric(df["valor"], errors="raise")
    if df["customer_unique_id"].isna().any():
        raise ValueError("customer_unique_id não pode ser nulo")
    return df.sort_values(["customer_unique_id", "data_compra"]).reset_index(drop=True)


def construir_coorte(
    pedidos: pd.DataFrame,
    data_corte: str | pd.Timestamp,
    horizonte_dias: int = 180,
    fim_observacao: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Monta uma coorte point-in-time com desfecho e censura explícitos.

    Convenção temporal:
    - histórico: compras com data_compra < data_corte;
    - desfecho: compras em [data_corte, data_corte + horizonte_dias);
    - censurado: janela incompleta e nenhuma recompra observada até o fim da base.
    """
    if horizonte_dias <= 0:
        raise ValueError("horizonte_dias deve ser positivo")

    df = preparar_pedidos(pedidos)
    corte = pd.Timestamp(data_corte)
    fim_janela = corte + pd.Timedelta(days=horizonte_dias)
    fim = pd.Timestamp(fim_observacao) if fim_observacao is not None else df["data_compra"].max()
    janela_completa = fim >= fim_janela

    historico = df[df["data_compra"] < corte]
    futuro = df[(df["data_compra"] >= corte) & (df["data_compra"] < fim_janela)]

    colunas = [
        "customer_unique_id",
        "data_corte",
        "primeira_compra",
        "ultima_compra",
        "pedidos_historico",
        "valor_total_historico",
        "ticket_medio_historico",
        "dias_desde_ultima_compra",
        "tempo_observado_dias",
        "compras_futuras",
        "recomprou",
        "censurado",
        "rotulo_recompra",
        "tempo_ate_recompra_dias",
    ]
    if historico.empty:
        return pd.DataFrame(columns=colunas)

    base = historico.groupby("customer_unique_id", as_index=False).agg(
        primeira_compra=("data_compra", "min"),
        ultima_compra=("data_compra", "max"),
        pedidos_historico=("data_compra", "size"),
        valor_total_historico=("valor", "sum"),
        ticket_medio_historico=("valor", "mean"),
    )
    base["data_corte"] = corte
    base["dias_desde_ultima_compra"] = (corte - base["ultima_compra"]).dt.days
    base["tempo_observado_dias"] = (corte - base["primeira_compra"]).dt.days

    if futuro.empty:
        base["compras_futuras"] = 0
        base["primeira_recompra"] = pd.NaT
    else:
        resumo_futuro = futuro.groupby("customer_unique_id", as_index=False).agg(
            compras_futuras=("data_compra", "size"),
            primeira_recompra=("data_compra", "min"),
        )
        base = base.merge(resumo_futuro, on="customer_unique_id", how="left")
        base["compras_futuras"] = base["compras_futuras"].fillna(0).astype(int)

    base["recomprou"] = base["compras_futuras"] > 0
    base["censurado"] = (not janela_completa) & (~base["recomprou"])
    base["rotulo_recompra"] = pd.Series(pd.NA, index=base.index, dtype="Int64")
    base.loc[base["recomprou"], "rotulo_recompra"] = 1
    base.loc[(~base["recomprou"]) & janela_completa, "rotulo_recompra"] = 0
    base["tempo_ate_recompra_dias"] = (base["primeira_recompra"] - corte).dt.days

    return base.loc[:, colunas].sort_values("customer_unique_id").reset_index(drop=True)
