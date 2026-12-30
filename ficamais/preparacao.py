"""Preparação da tabela fato de pedidos para a Fase 1.

Agrega itens, pagamentos e reviews por order_id ANTES de juntar com orders,
para não duplicar receita nem multiplicar linhas.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw")

# Compra elegível principal: status diferente de canceled e unavailable
STATUS_NAO_ELEGIVEIS = {"canceled", "unavailable"}


def ler_csv(nome: str) -> pd.DataFrame:
    caminho = RAW_DIR / nome
    if not caminho.is_file():
        raise FileNotFoundError(f"Arquivo não encontrado: {caminho}")
    return pd.read_csv(caminho, dtype=str)


def agregar_itens_por_pedido(itens: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por pedido com agregados de itens.

    Separa mercadoria (price) de frete (freight_value). Nunca soma
    price + payment_value como receita.
    """
    obrigatorias = ("order_id", "product_id", "seller_id", "price", "freight_value")
    faltantes = [c for c in obrigatorias if c not in itens.columns]
    if faltantes:
        raise ValueError(f"order_items: colunas faltantes: {', '.join(faltantes)}")

    itens_copia = itens.copy()
    itens_copia["price"] = pd.to_numeric(itens_copia["price"], errors="coerce")
    itens_copia["freight_value"] = pd.to_numeric(itens_copia["freight_value"], errors="coerce")

    return (
        itens_copia.groupby("order_id", as_index=False)
        .agg(
            qtd_itens=("product_id", "size"),
            produtos_distintos=("product_id", "nunique"),
            vendedores_distintos=("seller_id", "nunique"),
            valor_mercadorias=("price", "sum"),
            valor_frete=("freight_value", "sum"),
        )
        .sort_values("order_id")
        .reset_index(drop=True)
    )


def agregar_pagamentos_por_pedido(pagamentos: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por pedido com agregados de pagamentos.

    pagamento não é lucro nem receita; é apenas o valor pago registrado.
    """
    obrigatorias = ("order_id", "payment_type", "payment_installments", "payment_value")
    faltantes = [c for c in obrigatorias if c not in pagamentos.columns]
    if faltantes:
        raise ValueError(f"order_payments: colunas faltantes: {', '.join(faltantes)}")

    pag_copia = pagamentos.copy()
    pag_copia["payment_value"] = pd.to_numeric(pag_copia["payment_value"], errors="coerce")
    pag_copia["payment_installments"] = pd.to_numeric(pag_copia["payment_installments"], errors="coerce")

    return (
        pag_copia.groupby("order_id", as_index=False)
        .agg(
            registros_pagamento=("payment_value", "size"),
            valor_pago=("payment_value", "sum"),
            parcelas_maximas=("payment_installments", "max"),
            tipos_pagamento=("payment_type", "nunique"),
            tipos_pagamento_lista=("payment_type", lambda x: sorted(set(x.dropna()))),
        )
        .sort_values("order_id")
        .reset_index(drop=True)
    )


def agregar_reviews_por_pedido(reviews: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por pedido com agregados de reviews.

    Texto vazio não é neutro; review ausente permanece ausente (flags).
    """
    obrigatorias = ("review_id", "order_id", "review_score", "review_creation_date")
    faltantes = [c for c in obrigatorias if c not in reviews.columns]
    if faltantes:
        raise ValueError(f"order_reviews: colunas faltantes: {', '.join(faltantes)}")

    rev_copia = reviews.copy()
    rev_copia["review_score"] = pd.to_numeric(rev_copia["review_score"], errors="coerce")
    rev_copia["review_creation_date"] = pd.to_datetime(
        rev_copia["review_creation_date"], errors="coerce"
    )
    rev_copia["_review_detalhe"] = list(
        zip(rev_copia["review_creation_date"], rev_copia["review_score"])
    )
    colunas_agg = {
        "qtd_reviews": ("review_id", "size"),
        "nota_media": ("review_score", "mean"),
        "nota_minima": ("review_score", "min"),
        "primeira_review_criacao": ("review_creation_date", "min"),
        "reviews_detalhe": ("_review_detalhe", list),
    }
    if "review_answer_timestamp" in rev_copia.columns:
        rev_copia["review_answer_timestamp"] = pd.to_datetime(
            rev_copia["review_answer_timestamp"], errors="coerce"
        )
        colunas_agg["primeira_review_resposta"] = (
            "review_answer_timestamp",
            "min",
        )

    return (
        rev_copia.groupby("order_id", as_index=False)
        .agg(**colunas_agg)
        .sort_values("order_id")
        .reset_index(drop=True)
    )


def categorias_por_pedido(itens: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    """Categorias distintas dos produtos de cada pedido (sem duplicar pedido)."""
    obrigatorias_itens = ("order_id", "product_id")
    obrigatorias_products = ("product_id", "product_category_name")
    faltantes_itens = [c for c in obrigatorias_itens if c not in itens.columns]
    faltantes_products = [c for c in obrigatorias_products if c not in products.columns]
    if faltantes_itens:
        raise ValueError(f"order_items: colunas faltantes: {', '.join(faltantes_itens)}")
    if faltantes_products:
        raise ValueError(f"products: colunas faltantes: {', '.join(faltantes_products)}")

    itens_com_cat = itens.merge(
        products[["product_id", "product_category_name"]], on="product_id", how="left"
    )
    return (
        itens_com_cat.groupby("order_id")["product_category_name"]
        .agg(lambda x: sorted(set(x.dropna())))
        .reset_index(name="categorias_pedido")
    )


def montar_fato_pedidos(
    orders: pd.DataFrame,
    customers: pd.DataFrame,
    items: pd.DataFrame,
    payments: pd.DataFrame,
    reviews: pd.DataFrame,
    products: pd.DataFrame,
) -> pd.DataFrame:
    """Monta a tabela fato a partir das tabelas já carregadas (testável sem raw).

    Agrega itens, pagamentos e reviews por order_id ANTES de juntar com orders.
    Valida pedidos antes e depois dos joins e unicidade de order_id.
    """
    orders = orders.copy()
    n_orders_antes = len(orders)

    # Converter tipos nas colunas de orders
    orders["order_purchase_timestamp"] = pd.to_datetime(
        orders["order_purchase_timestamp"], errors="coerce"
    )
    orders["order_approved_at"] = pd.to_datetime(orders["order_approved_at"], errors="coerce")
    orders["order_delivered_carrier_date"] = pd.to_datetime(
        orders["order_delivered_carrier_date"], errors="coerce"
    )
    orders["order_delivered_customer_date"] = pd.to_datetime(
        orders["order_delivered_customer_date"], errors="coerce"
    )
    orders["order_estimated_delivery_date"] = pd.to_datetime(
        orders["order_estimated_delivery_date"], errors="coerce"
    )

    # Agregar antes do join (regra obrigatória)
    items_agg = agregar_itens_por_pedido(items)
    payments_agg = agregar_pagamentos_por_pedido(payments)
    reviews_agg = agregar_reviews_por_pedido(reviews)
    cats_agg = categorias_por_pedido(items, products)

    # Join com customers para obter customer_unique_id
    cliente_cols = [
        "customer_id",
        "customer_unique_id",
        "customer_zip_code_prefix",
        "customer_city",
        "customer_state",
    ]
    orders_com_cliente = orders.merge(
        customers[cliente_cols], on="customer_id", how="left"
    )

    # Juntar agregados
    fato = orders_com_cliente.merge(items_agg, on="order_id", how="left")
    fato = fato.merge(payments_agg, on="order_id", how="left")
    fato = fato.merge(reviews_agg, on="order_id", how="left")
    fato = fato.merge(cats_agg, on="order_id", how="left")

    # Flags de elegibilidade
    fato["eh_elegivel_principal"] = ~fato["order_status"].isin(STATUS_NAO_ELEGIVEIS)
    fato["eh_delivered"] = fato["order_status"] == "delivered"

    # Flags de ausência (sem transformar ausência silenciosamente em zero)
    fato["sem_itens"] = fato["qtd_itens"].isna()
    fato["sem_pagamento"] = fato["registros_pagamento"].isna()
    fato["sem_review"] = fato["qtd_reviews"].isna()

    # Preencher zeros apenas quando a semântica é explícita (ausência de itens/pagamento/review
    # significa que não houve valor registrado; flags acima preservam a informação de ausência)
    fato["qtd_itens"] = fato["qtd_itens"].fillna(0).astype(int)
    fato["produtos_distintos"] = fato["produtos_distintos"].fillna(0).astype(int)
    fato["vendedores_distintos"] = fato["vendedores_distintos"].fillna(0).astype(int)
    fato["valor_mercadorias"] = fato["valor_mercadorias"].fillna(0.0)
    fato["valor_frete"] = fato["valor_frete"].fillna(0.0)
    fato["registros_pagamento"] = fato["registros_pagamento"].fillna(0).astype(int)
    fato["valor_pago"] = fato["valor_pago"].fillna(0.0)
    fato["parcelas_maximas"] = fato["parcelas_maximas"].fillna(0).astype(int)
    fato["tipos_pagamento"] = fato["tipos_pagamento"].fillna(0).astype(int)
    fato["qtd_reviews"] = fato["qtd_reviews"].fillna(0).astype(int)

    # Nota média só faz sentido se tem review
    fato["nota_media"] = fato["nota_media"].astype("Float64")
    fato.loc[fato["sem_review"], "nota_media"] = pd.NA

    # Categorias do pedido (lista pode ser vazia quando sem itens)
    fato["categorias_pedido"] = fato["categorias_pedido"].apply(
        lambda x: x if isinstance(x, list) else []
    )

    # Validar unicidade
    if fato["order_id"].duplicated().any():
        n_dup = int(fato["order_id"].duplicated().sum())
        raise ValueError(f"fato: {n_dup} order_id duplicados após joins")

    # Validar contagem: 99.441 pedidos antes e depois dos joins
    n_pos_join = len(fato)
    if n_pos_join != n_orders_antes:
        raise ValueError(
            f"fato: {n_orders_antes} pedidos antes, {n_pos_join} após joins"
        )

    # Reconciliação payment_value vs price + freight_value
    # Não forçar igualdade nem apagar divergências; apenas calcular a diferença
    fato["diff_pagamento_menos_mercadoria_frete"] = (
        fato["valor_pago"] - (fato["valor_mercadorias"] + fato["valor_frete"])
    )

    return fato.sort_values("order_id").reset_index(drop=True)


def construir_fato_pedidos() -> pd.DataFrame:
    """Constrói a tabela fato com uma linha por order_id a partir de data/raw/."""
    orders = ler_csv("olist_orders_dataset.csv")
    customers = ler_csv("olist_customers_dataset.csv")
    items = ler_csv("olist_order_items_dataset.csv")
    payments = ler_csv("olist_order_payments_dataset.csv")
    reviews = ler_csv("olist_order_reviews_dataset.csv")
    products = ler_csv("olist_products_dataset.csv")
    return montar_fato_pedidos(orders, customers, items, payments, reviews, products)
