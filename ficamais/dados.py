from pathlib import Path

import pandas as pd

ARQUIVOS_OLIST: dict[str, tuple[str, ...]] = {
    "olist_orders_dataset.csv": (
        "order_id",
        "customer_id",
        "order_status",
        "order_purchase_timestamp",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ),
    "olist_customers_dataset.csv": (
        "customer_id",
        "customer_unique_id",
        "customer_zip_code_prefix",
        "customer_city",
        "customer_state",
    ),
    "olist_order_items_dataset.csv": (
        "order_id",
        "order_item_id",
        "product_id",
        "seller_id",
        "price",
        "freight_value",
    ),
    "olist_order_payments_dataset.csv": (
        "order_id",
        "payment_type",
        "payment_installments",
        "payment_value",
    ),
    "olist_order_reviews_dataset.csv": (
        "review_id",
        "order_id",
        "review_score",
        "review_comment_message",
        "review_creation_date",
    ),
    "olist_products_dataset.csv": (
        "product_id",
        "product_category_name",
    ),
    "olist_sellers_dataset.csv": (
        "seller_id",
        "seller_zip_code_prefix",
        "seller_city",
        "seller_state",
    ),
    "olist_geolocation_dataset.csv": (
        "geolocation_zip_code_prefix",
        "geolocation_lat",
        "geolocation_lng",
        "geolocation_city",
        "geolocation_state",
    ),
    "product_category_name_translation.csv": (
        "product_category_name",
        "product_category_name_english",
    ),
}


def validar_colunas(df: pd.DataFrame, obrigatorias: tuple[str, ...], nome: str) -> None:
    faltantes = [coluna for coluna in obrigatorias if coluna not in df.columns]
    if faltantes:
        raise ValueError(f"{nome}: colunas faltantes: {', '.join(faltantes)}")


def arquivos_faltantes(pasta: str | Path) -> list[str]:
    pasta = Path(pasta)
    return [nome for nome in ARQUIVOS_OLIST if not (pasta / nome).is_file()]


def resumo_arquivos(pasta: str | Path) -> pd.DataFrame:
    """Conta linhas e valida o cabeçalho sem carregar a base inteira na memória."""
    pasta = Path(pasta)
    linhas = []
    for nome, colunas in ARQUIVOS_OLIST.items():
        caminho = pasta / nome
        if not caminho.is_file():
            linhas.append({"arquivo": nome, "existe": False, "linhas": 0, "colunas_ok": False})
            continue
        cabecalho = pd.read_csv(caminho, nrows=0)
        validar_colunas(cabecalho, colunas, nome)
        with caminho.open("rb") as arquivo:
            total_linhas = sum(1 for _ in arquivo) - 1
        linhas.append(
            {"arquivo": nome, "existe": True, "linhas": max(total_linhas, 0), "colunas_ok": True}
        )
    return pd.DataFrame(linhas)


def agregar_itens_por_pedido(itens: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por pedido, separando mercadoria de frete.

    Categorias e vendedores continuam em tabelas auxiliares; esta agregação
    existe para o fato de pedido não duplicar receita em joins.
    """
    obrigatorias = ("order_id", "product_id", "seller_id", "price", "freight_value")
    validar_colunas(itens, obrigatorias, "order_items")
    return (
        itens.groupby("order_id", as_index=False)
        .agg(
            itens=("product_id", "size"),
            produtos_distintos=("product_id", "nunique"),
            vendedores_distintos=("seller_id", "nunique"),
            valor_mercadorias=("price", "sum"),
            valor_frete=("freight_value", "sum"),
        )
        .sort_values("order_id")
        .reset_index(drop=True)
    )


def agregar_pagamentos_por_pedido(pagamentos: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por pedido; pagamento não é somado à mercadoria como receita."""
    obrigatorias = ("order_id", "payment_type", "payment_installments", "payment_value")
    validar_colunas(pagamentos, obrigatorias, "order_payments")
    return (
        pagamentos.groupby("order_id", as_index=False)
        .agg(
            registros_pagamento=("payment_value", "size"),
            tipos_pagamento=("payment_type", "nunique"),
            parcelas_maximas=("payment_installments", "max"),
            valor_pago=("payment_value", "sum"),
        )
        .sort_values("order_id")
        .reset_index(drop=True)
    )
