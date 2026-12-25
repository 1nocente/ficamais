import pandas as pd

from .coortes import preparar_pedidos


def resumo_btyd(pedidos: pd.DataFrame, data_corte: str | pd.Timestamp) -> pd.DataFrame:
    """Resumo frequency/recency/T/monetary para modelos BG/NBD e Gamma-Gamma.

    - frequency: compras repetidas, excluindo a primeira;
    - recency: dias entre primeira e última compra;
    - T: dias entre primeira compra e data de corte;
    - monetary_value: valor médio das compras repetidas (0 para compra única).
    """
    df = preparar_pedidos(pedidos)
    corte = pd.Timestamp(data_corte)
    historico = df[df["data_compra"] < corte].copy()
    colunas = [
        "customer_unique_id",
        "frequency",
        "recency",
        "T",
        "monetary_value",
        "pedidos",
        "valor_medio_geral",
        "valor_total",
    ]
    if historico.empty:
        return pd.DataFrame(columns=colunas)

    historico["ordem_compra"] = historico.groupby("customer_unique_id").cumcount()
    repetidas = historico[historico["ordem_compra"] > 0]
    valor_repetidas = repetidas.groupby("customer_unique_id")["valor"].mean()

    resumo = historico.groupby("customer_unique_id", as_index=False).agg(
        primeira_compra=("data_compra", "min"),
        ultima_compra=("data_compra", "max"),
        pedidos=("data_compra", "size"),
        valor_medio_geral=("valor", "mean"),
        valor_total=("valor", "sum"),
    )
    resumo["frequency"] = resumo["pedidos"] - 1
    resumo["recency"] = (resumo["ultima_compra"] - resumo["primeira_compra"]).dt.days
    resumo["T"] = (corte - resumo["primeira_compra"]).dt.days
    resumo["monetary_value"] = resumo["customer_unique_id"].map(valor_repetidas).fillna(0.0)

    return resumo.loc[:, colunas].sort_values("customer_unique_id").reset_index(drop=True)
