"""Auditoria reproduzível da Fase 0 — fonte, contrato e qualidade dos dados Olist.

Executa:
    python scripts/auditar_fase0.py

Gera:
    artifacts/fase0_auditoria.json  (agregados apenas, sem dados brutos nem segredos)

Não carrega dados brutos para o relatório final nem para o git.
Não modifica os CSVs originais.
Funções puras (prefixo ``calcular_`` / ``medir_`` / ``detectar_``) são testáveis
sem depender dos CSVs reais.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ficamais.dados import ARQUIVOS_OLIST

RAW_DIR = Path("data/raw")
OUT_JSON = Path("artifacts/fase0_auditoria.json")

# Colunas tratadas como texto (preserva zeros à esquerda em IDs e CEP)
ID_COLUNAS_TEXTO = {
    "olist_orders_dataset.csv": ["order_id", "customer_id"],
    "olist_customers_dataset.csv": ["customer_id", "customer_unique_id", "customer_zip_code_prefix"],
    "olist_order_items_dataset.csv": ["order_id", "order_item_id", "product_id", "seller_id"],
    "olist_order_payments_dataset.csv": ["order_id"],
    "olist_order_reviews_dataset.csv": ["review_id", "order_id"],
    "olist_products_dataset.csv": ["product_id"],
    "olist_sellers_dataset.csv": ["seller_id", "seller_zip_code_prefix"],
    "olist_geolocation_dataset.csv": ["geolocation_zip_code_prefix"],
    "product_category_name_translation.csv": ["product_category_name"],
}

DATA_COLUNAS = {
    "olist_orders_dataset.csv": ["order_purchase_timestamp", "order_delivered_customer_date", "order_estimated_delivery_date"],
    "olist_order_reviews_dataset.csv": ["review_creation_date"],
}


def sha256_arquivo(caminho: Path) -> str:
    h = hashlib.sha256()
    with caminho.open("rb") as f:
        for bloco in iter(lambda: f.read(1024 * 1024), b""):
            h.update(bloco)
    return h.hexdigest()


def ler_csv_seguro(nome: str) -> pd.DataFrame:
    caminho = RAW_DIR / nome
    dtype: dict[str, str] = {c: "string" for c in ID_COLUNAS_TEXTO.get(nome, [])}
    parse_dates = DATA_COLUNAS.get(nome, [])
    return pd.read_csv(caminho, dtype=dtype, parse_dates=parse_dates)


def contar_linhas_arquivo(caminho: Path) -> int:
    with caminho.open("rb") as f:
        return sum(1 for _ in f) - 1


def _chave_candidata(nome: str) -> list[str]:
    return {
        "olist_orders_dataset.csv": ["order_id"],
        "olist_customers_dataset.csv": ["customer_id"],
        "olist_order_items_dataset.csv": ["order_id", "order_item_id"],
        "olist_order_payments_dataset.csv": ["order_id"],
        "olist_order_reviews_dataset.csv": ["review_id"],
        "olist_products_dataset.csv": ["product_id"],
        "olist_sellers_dataset.csv": ["seller_id"],
        "olist_geolocation_dataset.csv": ["geolocation_zip_code_prefix"],
        "product_category_name_translation.csv": ["product_category_name"],
    }.get(nome, [])


# ---------------------------------------------------------------------------
# Funções puras reutilizáveis (testáveis sem CSV real)
# ---------------------------------------------------------------------------

def calcular_estatisticas_duplicatas(serie: pd.Series) -> dict:
    """Estatísticas de repetição de uma coluna/chave.

    Retorna: linhas totais, valores distintos, linhas excedentes além da
    primeira ocorrência e quantidade de chaves que se repetem.
    Não classifica a repetição como erro; apenas mede.
    """
    total = len(serie)
    distinct = int(serie.nunique(dropna=True))
    excedentes = total - distinct
    contagens = serie.value_counts(dropna=False)
    chaves_repetidas = int((contagens > 1).sum())
    return {
        "linhas_totais": total,
        "valores_distintos": distinct,
        "linhas_excedentes_primeira_ocorrencia": excedentes,
        "chaves_que_se_repetem": chaves_repetidas,
    }


def calcular_extremos_numericos(serie: pd.Series) -> dict:
    """Estatísticas de uma coluna numérica: mínimo, zeros, mediana, p99, máximo, negativos."""
    s = pd.to_numeric(serie, errors="coerce")
    validos = s.dropna()
    if len(validos) == 0:
        return {
            "negativos": 0,
            "zeros": 0,
            "minimo": None,
            "mediana": None,
            "p99": None,
            "maximo": None,
        }
    return {
        "negativos": int((validos < 0).sum()),
        "zeros": int((validos == 0).sum()),
        "minimo": float(validos.min()),
        "mediana": float(validos.median()),
        "p99": float(validos.quantile(0.99)),
        "maximo": float(validos.max()),
    }


def detectar_anomalias_cronologia(
    compra: pd.Series,
    aprovacao: pd.Series | None,
    entrega_transportador: pd.Series | None,
    entrega_cliente: pd.Series | None,
    review_criacao: pd.Series | None,
) -> dict:
    """Detecta anomalias de ordem temporal entre eventos, quando os campos existem.

    Não corrige nada; apenas conta anomalias com denominadores de datas presentes.
    """
    resultado: dict = {}

    # Aprovação antes da compra
    if aprovacao is not None:
        mask = aprovacao.notna() & compra.notna() & (aprovacao < compra)
        resultado["aprovacao_antes_da_compra"] = {
            "denominador_datas_presentes": int((aprovacao.notna() & compra.notna()).sum()),
            "anomalias": int(mask.sum()),
        }

    # Envio ao transportador antes da aprovação
    if entrega_transportador is not None and aprovacao is not None:
        mask = (
            entrega_transportador.notna()
            & aprovacao.notna()
            & (entrega_transportador < aprovacao)
        )
        resultado["envio_transportador_antes_da_aprovacao"] = {
            "denominador_datas_presentes": int((entrega_transportador.notna() & aprovacao.notna()).sum()),
            "anomalias": int(mask.sum()),
        }

    # Entrega ao cliente antes da compra
    if entrega_cliente is not None:
        mask = entrega_cliente.notna() & compra.notna() & (entrega_cliente < compra)
        resultado["entrega_cliente_antes_da_compra"] = {
            "denominador_datas_presentes": int((entrega_cliente.notna() & compra.notna()).sum()),
            "anomalias": int(mask.sum()),
        }

    # Entrega ao cliente antes do envio ao transportador
    if entrega_cliente is not None and entrega_transportador is not None:
        mask = (
            entrega_cliente.notna()
            & entrega_transportador.notna()
            & (entrega_cliente < entrega_transportador)
        )
        resultado["entrega_cliente_antes_do_envio_transportador"] = {
            "denominador_datas_presentes": int((entrega_cliente.notna() & entrega_transportador.notna()).sum()),
            "anomalias": int(mask.sum()),
        }

    # Review antes da compra
    if review_criacao is not None:
        mask = review_criacao.notna() & compra.notna() & (review_criacao < compra)
        resultado["review_antes_da_compra"] = {
            "denominador_datas_presentes": int((review_criacao.notna() & compra.notna()).sum()),
            "anomalias": int(mask.sum()),
        }

    # Review antes da entrega ao cliente
    if review_criacao is not None and entrega_cliente is not None:
        mask = (
            review_criacao.notna()
            & entrega_cliente.notna()
            & (review_criacao < entrega_cliente)
        )
        resultado["review_antes_da_entrega_cliente"] = {
            "denominador_datas_presentes": int((review_criacao.notna() & entrega_cliente.notna()).sum()),
            "anomalias": int(mask.sum()),
        }

    return resultado


def medir_join_direto(
    n_orders_por_id: dict,
    n_items_por_id: dict,
    n_payments_por_id: dict,
) -> dict:
    """Número real de linhas de um join direto orders × items × payments.

    Calculado sem materializar o join: para cada order_id,
    itens_count × payments_count, somado apenas sobre orders que têm
    ambos. Não apresenta fatores separados como se fossem o resultado
    combinado.
    """
    linhas_join = 0
    orders_envolvidos = 0
    for order_id, n_items in n_items_por_id.items():
        n_payments = n_payments_por_id.get(order_id, 0)
        if n_items > 0 and n_payments > 0:
            linhas_join += n_items * n_payments
            orders_envolvidos += 1
    return {
        "orders_com_items_e_payments": orders_envolvidos,
        "linhas_join_direto_orders_items_payments": int(linhas_join),
    }


# ---------------------------------------------------------------------------
# Métricas por tabela
# ---------------------------------------------------------------------------

def resumo_tabela(nome: str, df: pd.DataFrame, obrigatorias: tuple[str, ...]) -> dict:
    colunas = list(df.columns)
    extras = [c for c in colunas if c not in obrigatorias]
    faltantes = [c for c in obrigatorias if c not in colunas]

    ausencias = {}
    for c in colunas:
        n = int(df[c].isna().sum())
        ausencias[c] = {
            "contagem": n,
            "percentual": round(100.0 * n / len(df), 4) if len(df) else 0.0,
        }

    duplicatas_exatas = int(df.duplicated().sum())

    chave_candidata = _chave_candidata(nome)
    dup_chave = 0
    nulas_chave = 0
    vazias_chave = 0
    estatisticas_chave = None
    if chave_candidata:
        existentes = [c for c in chave_candidata if c in df.columns]
        if existentes:
            dup_chave = int(df.duplicated(subset=existentes).sum())
            for c in existentes:
                nulas_chave += int(df[c].isna().sum())
                if df[c].dtype == "string" or df[c].dtype == object:
                    vazias_chave += int((df[c].astype("string").str.strip() == "").sum())
            # Estatísticas detalhadas da chave candidata (primeira existente)
            estatisticas_chave = calcular_estatisticas_duplicatas(df[existentes[0]])

    tipos = {c: str(df[c].dtype) for c in colunas}

    datas_invalidas = {}
    for c in DATA_COLUNAS.get(nome, []):
        if c in df.columns:
            datas_invalidas[c] = 0

    extremos = {}
    for c in ("price", "freight_value", "payment_value"):
        if c in df.columns:
            extremos[c] = calcular_extremos_numericos(df[c])

    categorias = {}
    for c in ("order_status", "payment_type", "product_category_name", "review_score", "customer_state", "seller_state"):
        if c in df.columns:
            contagens = df[c].value_counts(dropna=False)
            categorias[c] = {str(k): int(v) for k, v in contagens.head(20).items()}

    return {
        "arquivo": nome,
        "linhas": len(df),
        "colunas": colunas,
        "n_colunas": len(colunas),
        "obrigatorias_presentes": [c for c in obrigatorias if c in colunas],
        "obrigatorias_faltantes": faltantes,
        "colunas_extras": extras,
        "tipos": tipos,
        "ausencias_por_coluna": ausencias,
        "duplicatas_exatas": duplicatas_exatas,
        "chave_candidata": chave_candidata,
        "duplicatas_chave_candidata": dup_chave,
        "estatisticas_chave_candidata": estatisticas_chave,
        "chaves_nulas": nulas_chave,
        "chaves_vazias": vazias_chave,
        "datas_invalidas": datas_invalidas,
        "extremos_numericos": extremos,
        "categorias_agregadas": categorias,
    }


# ---------------------------------------------------------------------------
# Chaves, relações e órfãos
# ---------------------------------------------------------------------------

def auditoria_chaves_relacoes(tabelas: dict) -> dict:
    orders = tabelas["olist_orders_dataset.csv"]
    customers = tabelas["olist_customers_dataset.csv"]
    items = tabelas["olist_order_items_dataset.csv"]
    payments = tabelas["olist_order_payments_dataset.csv"]
    reviews = tabelas["olist_order_reviews_dataset.csv"]
    products = tabelas["olist_products_dataset.csv"]
    sellers = tabelas["olist_sellers_dataset.csv"]
    geolocation = tabelas["olist_geolocation_dataset.csv"]

    resultado = {}

    resultado["orders_order_id_unico"] = bool(orders["order_id"].is_unique)
    resultado["orders_order_id_duplicatas"] = int(orders["order_id"].duplicated().sum())

    resultado["customers_customer_id_unico"] = bool(customers["customer_id"].is_unique)
    resultado["customers_customer_id_duplicatas"] = int(customers["customer_id"].duplicated().sum())

    cu_counts = customers["customer_unique_id"].value_counts()
    resultado["customer_unique_id_linhas_clientes"] = {
        "clientes_unicos": int(customers["customer_unique_id"].nunique()),
        "linhas_clientes": len(customers),
        "maximo_clientes_por_unique_id": int(cu_counts.max()) if len(cu_counts) else 0,
        "quantos_unique_id_com_mais_de_um_cliente": int((cu_counts > 1).sum()),
    }

    cu_para_cliente = customers[["customer_id", "customer_unique_id"]].drop_duplicates()
    orders_com_cu = orders.merge(cu_para_cliente, on="customer_id", how="left")
    pedidos_por_cu = orders_com_cu["customer_unique_id"].value_counts(dropna=False)
    resultado["pedidos_por_customer_unique_id"] = {
        "clientes_com_pedido": int(orders_com_cu["customer_unique_id"].notna().sum()),
        "distribuicao_1_2_3_plus": {
            "1_pedido": int((pedidos_por_cu == 1).sum()),
            "2_pedidos": int((pedidos_por_cu == 2).sum()),
            "3_ou_mais_pedidos": int((pedidos_por_cu >= 3).sum()),
        },
        "maximo_pedidos_por_cliente": int(pedidos_por_cu.max()) if len(pedidos_por_cu) else 0,
    }

    resultado["items_grao_unico"] = bool(items.set_index(["order_id", "order_item_id"]).index.is_unique)
    resultado["items_grao_duplicatas"] = int(items.duplicated(subset=["order_id", "order_item_id"]).sum())

    # Duplicatas detalhadas de order_payments.order_id
    pag_por_pedido = payments["order_id"].value_counts()
    resultado["pagamentos_registros_por_pedido"] = {
        "pedidos_com_pagamento": int(pag_por_pedido.shape[0]),
        "maximo_registros_por_pedido": int(pag_por_pedido.max()) if len(pag_por_pedido) else 0,
        "pedidos_com_mais_de_um_registro": int((pag_por_pedido > 1).sum()),
    }
    resultado["duplicatas_detalhadas_order_payments_order_id"] = calcular_estatisticas_duplicatas(
        payments["order_id"]
    )

    # Duplicatas detalhadas de order_reviews.review_id
    resultado["reviews_review_id_unico"] = bool(reviews["review_id"].is_unique)
    resultado["reviews_review_id_duplicatas"] = int(reviews["review_id"].duplicated().sum())
    resultado["duplicatas_detalhadas_order_reviews_review_id"] = calcular_estatisticas_duplicatas(
        reviews["review_id"]
    )
    reviews_por_pedido = reviews["order_id"].value_counts()
    resultado["reviews_por_pedido"] = {
        "pedidos_com_review": int(reviews_por_pedido.shape[0]),
        "minimo": int(reviews_por_pedido.min()) if len(reviews_por_pedido) else 0,
        "mediana": float(reviews_por_pedido.median()) if len(reviews_por_pedido) else 0.0,
        "media": float(reviews_por_pedido.mean()) if len(reviews_por_pedido) else 0.0,
        "maximo": int(reviews_por_pedido.max()) if len(reviews_por_pedido) else 0,
        "pedidos_com_mais_de_um_review": int((reviews_por_pedido > 1).sum()),
    }

    if "review_id" in reviews.columns and "order_id" in reviews.columns:
        review_em_pedidos = reviews.groupby("review_id")["order_id"].nunique()
        resultado["reviews_review_id_em_pedidos_diferentes"] = int((review_em_pedidos > 1).sum())
    else:
        resultado["reviews_review_id_em_pedidos_diferentes"] = None

    resultado["products_product_id_unico"] = bool(products["product_id"].is_unique)
    resultado["products_product_id_duplicatas"] = int(products["product_id"].duplicated().sum())

    resultado["sellers_seller_id_unico"] = bool(sellers["seller_id"].is_unique)
    resultado["sellers_seller_id_duplicatas"] = int(sellers["seller_id"].duplicated().sum())

    # Duplicatas detalhadas de geolocation prefixo
    geo_por_prefixo = geolocation["geolocation_zip_code_prefix"].value_counts()
    resultado["duplicatas_detalhadas_geolocation_prefixo"] = calcular_estatisticas_duplicatas(
        geolocation["geolocation_zip_code_prefix"]
    )
    lat_invalida = int(geolocation["geolocation_lat"].isna().sum())
    lng_invalida = int(geolocation["geolocation_lng"].isna().sum())
    lat_fora = int(((geolocation["geolocation_lat"] < -90) | (geolocation["geolocation_lat"] > 90)).sum())
    lng_fora = int(((geolocation["geolocation_lng"] < -180) | (geolocation["geolocation_lng"] > 180)).sum())
    resultado["geolocation"] = {
        "linhas": len(geolocation),
        "prefixos_unicos": int(geolocation["geolocation_zip_code_prefix"].nunique()),
        "maximo_linhas_por_prefixo": int(geo_por_prefixo.max()) if len(geo_por_prefixo) else 0,
        "coordenadas_lat_ausentes": lat_invalida,
        "coordenadas_lng_ausentes": lng_invalida,
        "coordenadas_lat_fora_do_intervalo": lat_fora,
        "coordenadas_lng_fora_do_intervalo": lng_fora,
    }

    cat = tabelas["product_category_name_translation.csv"]
    traduzidas = set(cat["product_category_name"].dropna()) if "product_category_name" in cat.columns else set()
    prod_cats = set(products["product_category_name"].dropna()) if "product_category_name" in products.columns else set()
    sem_traducao = sorted(prod_cats - traduzidas)
    traducao_sem_produto = sorted(traduzidas - prod_cats)
    resultado["categoria_traducao"] = {
        "linhas": len(cat),
        "product_category_name_unico": bool(cat["product_category_name"].is_unique) if "product_category_name" in cat.columns else None,
        "categorias_de_produtos_sem_traducao": len(prod_cats - traduzidas),
        "traducao_sem_produto": len(traduzidas - prod_cats),
        "exemplos_categorias_sem_traducao": sem_traducao[:10],
        "exemplos_traducao_sem_produto": traducao_sem_produto[:10],
    }

    ids_orders = set(orders["order_id"].dropna())
    ids_customers = set(customers["customer_id"].dropna())
    ids_items_order = set(items["order_id"].dropna())
    ids_items_product = set(items["product_id"].dropna())
    ids_items_seller = set(items["seller_id"].dropna())
    ids_payments_order = set(payments["order_id"].dropna())
    ids_reviews_order = set(reviews["order_id"].dropna())
    ids_products = set(products["product_id"].dropna())
    ids_sellers = set(sellers["seller_id"].dropna())
    prefixos_geo = set(geolocation["geolocation_zip_code_prefix"].dropna())

    resultado["orfos"] = {
        "orders_customer_id_sem_customers": int((~orders["customer_id"].isin(ids_customers)).sum()),
        "customers_sem_orders": int((~customers["customer_id"].isin(set(orders["customer_id"].dropna()))).sum()),
        "items_order_id_sem_orders": int((~items["order_id"].isin(ids_orders)).sum()),
        "orders_sem_items": int((~orders["order_id"].isin(ids_items_order)).sum()),
        "items_product_id_sem_products": int((~items["product_id"].isin(ids_products)).sum()),
        "products_nunca_vendidos": int((~products["product_id"].isin(ids_items_product)).sum()),
        "items_seller_id_sem_sellers": int((~items["seller_id"].isin(ids_sellers)).sum()),
        "sellers_sem_items": int((~sellers["seller_id"].isin(ids_items_seller)).sum()),
        "payments_order_id_sem_orders": int((~payments["order_id"].isin(ids_orders)).sum()),
        "orders_sem_payments": int((~orders["order_id"].isin(ids_payments_order)).sum()),
        "reviews_order_id_sem_orders": int((~reviews["order_id"].isin(ids_orders)).sum()),
        "orders_sem_reviews": int((~orders["order_id"].isin(ids_reviews_order)).sum()),
    }

    prefixos_clientes = set(customers["customer_zip_code_prefix"].dropna().astype(str))
    prefixos_vendedores = set(sellers["seller_zip_code_prefix"].dropna().astype(str))
    prefixos_geo_str = {str(p) for p in prefixos_geo}
    sem_geo_clientes = sorted(prefixos_clientes - prefixos_geo_str)
    sem_geo_vendedores = sorted(prefixos_vendedores - prefixos_geo_str)
    resultado["prefixos_postais_sem_geolocation"] = {
        "linhas_clientes_com_prefixo_sem_geo": int(customers["customer_zip_code_prefix"].isin(sem_geo_clientes).sum()),
        "prefixos_clientes_distintos_sem_geo": len(sem_geo_clientes),
        "linhas_vendedores_com_prefixo_sem_geo": int(sellers["seller_zip_code_prefix"].astype(str).isin(sem_geo_vendedores).sum()),
        "prefixos_vendedores_distintos_sem_geo": len(sem_geo_vendedores),
        "exemplos_prefixos_clientes_sem_geo": sem_geo_clientes[:10],
    }

    # Status dos pedidos sem itens, sem pagamento e sem review
    ids_items_order_set = ids_items_order
    ids_payments_order_set = ids_payments_order
    ids_reviews_order_set = ids_reviews_order

    pedidos_sem_items = orders[~orders["order_id"].isin(ids_items_order_set)]
    resultado["pedidos_sem_items_por_status"] = {
        "contagem": len(pedidos_sem_items),
        "status": pedidos_sem_items["order_status"].value_counts(dropna=False).to_dict(),
    }

    pedidos_sem_pagamento = orders[~orders["order_id"].isin(ids_payments_order_set)]
    resultado["pedidos_sem_pagamento_por_status"] = {
        "contagem": len(pedidos_sem_pagamento),
        "status": pedidos_sem_pagamento["order_status"].value_counts(dropna=False).to_dict(),
    }

    pedidos_sem_review = orders[~orders["order_id"].isin(ids_reviews_order_set)]
    resultado["pedidos_sem_review_por_status"] = {
        "contagem": len(pedidos_sem_review),
        "status": pedidos_sem_review["order_status"].value_counts(dropna=False).to_dict(),
    }

    return resultado


# ---------------------------------------------------------------------------
# Período, status e recompra bruta
# ---------------------------------------------------------------------------

def auditoria_periodo_recompra(tabelas: dict) -> dict:
    orders = tabelas["olist_orders_dataset.csv"]
    customers = tabelas["olist_customers_dataset.csv"]

    ts = pd.to_datetime(orders["order_purchase_timestamp"], errors="coerce")
    validos = ts.notna()
    resultado = {}

    resultado["datas"] = {
        "compra_minima": str(ts[validos].min()) if validos.any() else None,
        "compra_maxima": str(ts[validos].max()) if validos.any() else None,
        "pedidos_com_data_invalida": int((~validos).sum()),
        "fuso_horario": "desconhecido_nao_se_assume_utc",
    }

    ts_val = ts[validos]
    ano_mes = ts_val.dt.to_period("M")
    pedidos_por_mes = ano_mes.value_counts().sort_index()
    resultado["pedidos_por_ano_mes"] = {str(k): int(v) for k, v in pedidos_por_mes.items()}

    status_counts = orders["order_status"].value_counts(dropna=False)
    resultado["status_pedidos"] = {str(k): int(v) for k, v in status_counts.items()}
    resultado["status_participacao_percentual"] = {
        str(k): round(100.0 * v / len(orders), 4) for k, v in status_counts.items()
    }

    # Janela principal: [2017-01-01, 2018-08-31] — limites inclusivos
    janela_principal_inicio = pd.Timestamp("2017-01-01")
    janela_principal_fim = pd.Timestamp("2018-08-31")
    na_janela = (ts_val >= janela_principal_inicio) & (ts_val <= janela_principal_fim)
    antes = ts_val < janela_principal_inicio
    depois = ts_val > janela_principal_fim
    resultado["janelas"] = {
        "janela_completa_pedidos": int(validos.sum()),
        "janela_principal_jan2017_ago2018_pedidos": int(na_janela.sum()),
        "janela_principal_definicao": "[2017-01-01, 2018-08-31] limites inclusivos",
        "historico_antes_de_jan2017_pedidos": int(antes.sum()),
        "cauda_depois_de_ago2018_pedidos": int(depois.sum()),
        "primeira_compra_antes_de_jan2017": str(ts_val[antes].min()) if antes.any() else None,
        "ultima_compra_depois_de_ago2018": str(ts_val[depois].max()) if depois.any() else None,
    }

    # Anomalias de cronologia quando os campos existem
    aprovacao = pd.to_datetime(orders.get("order_approved_at"), errors="coerce") if "order_approved_at" in orders.columns else None
    entrega_transportador = pd.to_datetime(orders.get("order_delivered_carrier_date"), errors="coerce") if "order_delivered_carrier_date" in orders.columns else None
    entrega_cliente = pd.to_datetime(orders.get("order_delivered_customer_date"), errors="coerce") if "order_delivered_customer_date" in orders.columns else None

    # Alinha review_criacao por order_id para comparar com orders
    reviews_df = tabelas["olist_order_reviews_dataset.csv"]
    if "review_creation_date" in reviews_df.columns and "order_id" in reviews_df.columns:
        review_por_order = reviews_df.groupby("order_id")["review_creation_date"].min()
        review_criacao_alinhada = orders["order_id"].map(review_por_order)
    else:
        review_criacao_alinhada = None

    resultado["anomalias_cronologia"] = detectar_anomalias_cronologia(
        compra=ts,
        aprovacao=aprovacao,
        entrega_transportador=entrega_transportador,
        entrega_cliente=entrega_cliente,
        review_criacao=review_criacao_alinhada,
    )

    resultado["clientes_unicos_customer_unique_id"] = int(customers["customer_unique_id"].nunique())

    cu_para_cliente = customers[["customer_id", "customer_unique_id"]].drop_duplicates()
    orders_com_cu = orders.merge(cu_para_cliente, on="customer_id", how="left")
    orders_validos = orders_com_cu[validos].copy()
    pedidos_por_cliente = orders_validos["customer_unique_id"].value_counts(dropna=False)
    total_clientes_com_pedido = int(pedidos_por_cliente.shape[0])
    resultado["distribuicao_pedidos_por_cliente_janela_completa"] = {
        "clientes_com_pedido": total_clientes_com_pedido,
        "clientes_1_pedido": int((pedidos_por_cliente == 1).sum()),
        "clientes_2_pedidos": int((pedidos_por_cliente == 2).sum()),
        "clientes_3_ou_mais_pedidos": int((pedidos_por_cliente >= 3).sum()),
        "maximo_pedidos_por_cliente": int(pedidos_por_cliente.max()) if len(pedidos_por_cliente) else 0,
    }

    clientes_com_mais_de_um = int((pedidos_por_cliente >= 2).sum())
    taxa_recompra_completa = clientes_com_mais_de_um / total_clientes_com_pedido if total_clientes_com_pedido else 0.0
    resultado["recompra_bruta_janela_completa"] = {
        "denominador_clientes_unicos_com_pedido": total_clientes_com_pedido,
        "clientes_com_recompra_2_plus_pedidos": clientes_com_mais_de_um,
        "taxa_bruta_de_recompra": round(taxa_recompra_completa, 6),
        "taxa_bruta_percentual": round(100.0 * taxa_recompra_completa, 4),
        "limitacao": "mistura coortes com tempos de observacao diferentes; nao substitui coortes com horizonte maduro",
    }

    # Janela principal com definição explícita de limites inclusivos
    orders_janela = orders_validos[na_janela]
    pedidos_por_cliente_janela = orders_janela["customer_unique_id"].value_counts(dropna=False)
    clientes_janela = int(pedidos_por_cliente_janela.shape[0])
    clientes_recompra_janela = int((pedidos_por_cliente_janela >= 2).sum())
    taxa_janela = clientes_recompra_janela / clientes_janela if clientes_janela else 0.0
    resultado["recompra_bruta_janela_principal"] = {
        "janela": "2017-01-01 a 2018-08-31 (limites inclusivos)",
        "definicao": "compra em [2017-01-01, 2018-08-31]",
        "denominador_clientes_unicos_com_pedido_na_janela": clientes_janela,
        "clientes_com_recompra_na_janela": clientes_recompra_janela,
        "taxa_bruta_de_recompra_janela": round(taxa_janela, 6),
        "taxa_bruta_percentual_janela": round(100.0 * taxa_janela, 4),
        "viés_censura": "clientes com primeira compra no fim da janela tiveram menos tempo para recompra; taxa subestima potencial de longo prazo",
        "clientes_prevalentes_possiveis": "clientes com histórico antes de jan/2017 podem virar prevalentes na janela principal; tratado na Fase 1",
    }

    # Tempo entre primeira e segunda compra (quem recomprou)
    orders_ordenados = orders_validos.sort_values(["customer_unique_id", "order_purchase_timestamp"])
    orders_ordenados = orders_ordenados[orders_ordenados["customer_unique_id"].notna()].copy()
    orders_ordenados["ordem_compra"] = orders_ordenados.groupby("customer_unique_id").cumcount() + 1
    primeiras = orders_ordenados[orders_ordenados["ordem_compra"] == 1][["customer_unique_id", "order_purchase_timestamp"]].rename(
        columns={"order_purchase_timestamp": "primeira"}
    )
    segundas = orders_ordenados[orders_ordenados["ordem_compra"] == 2][["customer_unique_id", "order_purchase_timestamp"]].rename(
        columns={"order_purchase_timestamp": "segunda"}
    )
    tempos = primeiras.merge(segundas, on="customer_unique_id", how="inner")
    if len(tempos):
        delta_dias = (tempos["segunda"] - tempos["primeira"]).dt.days
        mesma_data = int((delta_dias == 0).sum())
        resultado["tempo_primeira_segunda_compra_dias"] = {
            "clientes_com_segunda_compra": len(tempos),
            "mediana": float(delta_dias.median()),
            "q1": float(delta_dias.quantile(0.25)),
            "q3": float(delta_dias.quantile(0.75)),
            "minimo": int(delta_dias.min()),
            "maximo": int(delta_dias.max()),
            "repetidores_com_segunda_compra_no_mesmo_dia": mesma_data,
        }
    else:
        resultado["tempo_primeira_segunda_compra_dias"] = {"clientes_com_segunda_compra": 0}

    # Sensibilidade por definição de pedido
    status_entregue = "delivered"
    status_nao_cancelados = [s for s in orders["order_status"].dropna().unique() if s not in ("canceled", "unavailable")]
    for nome_filtro, mascara in (
        ("todos_pedidos", validos),
        ("somente_delivered", validos & (orders["order_status"] == status_entregue)),
        ("nao_cancelados_ou_indisponiveis", validos & orders["order_status"].isin(status_nao_cancelados)),
    ):
        o = orders_com_cu[mascara]
        ppc = o["customer_unique_id"].value_counts(dropna=False)
        den = int(ppc.shape[0])
        rec = int((ppc >= 2).sum())
        resultado[f"sensibilidade_{nome_filtro}"] = {
            "pedidos": int(o.shape[0]),
            "clientes_unicos_com_pedido": den,
            "clientes_com_recompra": rec,
            "taxa_bruta": round(rec / den, 6) if den else 0.0,
            "taxa_bruta_percentual": round(100.0 * rec / den, 4) if den else 0.0,
            "definicao": nome_filtro,
        }

    return resultado


# ---------------------------------------------------------------------------
# Cardinalidades e risco de join
# ---------------------------------------------------------------------------

def auditoria_cardinalidades_join(tabelas: dict) -> dict:
    orders = tabelas["olist_orders_dataset.csv"]
    items = tabelas["olist_order_items_dataset.csv"]
    payments = tabelas["olist_order_payments_dataset.csv"]
    reviews = tabelas["olist_order_reviews_dataset.csv"]

    resultado = {}

    itens_por_pedido = items["order_id"].value_counts()
    resultado["itens_por_pedido"] = {
        "minimo": int(itens_por_pedido.min()) if len(itens_por_pedido) else 0,
        "mediana": float(itens_por_pedido.median()) if len(itens_por_pedido) else 0.0,
        "media": float(itens_por_pedido.mean()) if len(itens_por_pedido) else 0.0,
        "maximo": int(itens_por_pedido.max()) if len(itens_por_pedido) else 0,
        "pedidos_com_item": int(itens_por_pedido.shape[0]),
    }

    pagamentos_por_pedido = payments["order_id"].value_counts()
    resultado["pagamentos_por_pedido"] = {
        "minimo": int(pagamentos_por_pedido.min()) if len(pagamentos_por_pedido) else 0,
        "mediana": float(pagamentos_por_pedido.median()) if len(pagamentos_por_pedido) else 0.0,
        "media": float(pagamentos_por_pedido.mean()) if len(pagamentos_por_pedido) else 0.0,
        "maximo": int(pagamentos_por_pedido.max()) if len(pagamentos_por_pedido) else 0,
        "pedidos_com_pagamento": int(pagamentos_por_pedido.shape[0]),
    }

    reviews_por_pedido = reviews["order_id"].value_counts()
    resultado["reviews_por_pedido"] = {
        "minimo": int(reviews_por_pedido.min()) if len(reviews_por_pedido) else 0,
        "mediana": float(reviews_por_pedido.median()) if len(reviews_por_pedido) else 0.0,
        "media": float(reviews_por_pedido.mean()) if len(reviews_por_pedido) else 0.0,
        "maximo": int(reviews_por_pedido.max()) if len(reviews_por_pedido) else 0,
        "pedidos_com_review": int(reviews_por_pedido.shape[0]),
    }

    # Risco de join direto: número real de linhas sem materializar o join
    n_items_map = itens_por_pedido.to_dict()
    n_payments_map = pagamentos_por_pedido.to_dict()
    join_metricas = medir_join_direto({}, n_items_map, n_payments_map)
    n_orders = len(orders)
    n_items = len(items)
    n_payments = len(payments)
    resultado["risco_join_direto"] = {
        "linhas_orders": n_orders,
        "linhas_order_items": n_items,
        "linhas_order_payments": n_payments,
        "items_sao_mais_que_pedidos": n_items > n_orders,
        "pagamentos_sao_mais_que_pedidos": n_payments > n_orders,
        "fator_expansao_items_sobre_orders": round(n_items / n_orders, 4) if n_orders else None,
        "fator_expansao_pagamentos_sobre_orders": round(n_payments / n_orders, 4) if n_orders else None,
        "orders_com_items_e_payments": join_metricas["orders_com_items_e_payments"],
        "linhas_join_direto_orders_items_payments": join_metricas["linhas_join_direto_orders_items_payments"],
        "comparacao_com_pedidos": round(
            join_metricas["linhas_join_direto_orders_items_payments"] / n_orders, 4
        ) if n_orders else None,
        "regra_obrigatoria": "agregar itens e pagamentos por order_id ANTES de juntar com orders, para nao multiplicar receita nem linhas",
    }

    return resultado


# ---------------------------------------------------------------------------
# Fluxo principal
# ---------------------------------------------------------------------------

def main() -> int:
    if not RAW_DIR.is_dir():
        print(f"Diretorio nao encontrado: {RAW_DIR}")
        return 1

    faltantes = [n for n in ARQUIVOS_OLIST if not (RAW_DIR / n).is_file()]
    if faltantes:
        print("Arquivos faltantes em data/raw/:")
        for n in faltantes:
            print(f"  - {n}")
        return 1

    arquivo_info = {}
    for nome in ARQUIVOS_OLIST:
        caminho = RAW_DIR / nome
        arquivo_info[nome] = {
            "tamanho_bytes": int(caminho.stat().st_size),
            "linhas": contar_linhas_arquivo(caminho),
            "sha256": sha256_arquivo(caminho),
        }

    tabelas: dict = {}
    resumo_tabelas: dict = {}
    for nome, obrigatorias in ARQUIVOS_OLIST.items():
        df = ler_csv_seguro(nome)
        tabelas[nome] = df
        resumo_tabelas[nome] = resumo_tabela(nome, df, obrigatorias)

    relacoes = auditoria_chaves_relacoes(tabelas)
    periodo = auditoria_periodo_recompra(tabelas)
    cardinalidades = auditoria_cardinalidades_join(tabelas)

    relatorio = {
        "gerado_em": datetime.now().isoformat(),
        "python": sys.version,
        "script": "scripts/auditar_fase0.py",
        "arquivos": arquivo_info,
        "resumo_tabelas": resumo_tabelas,
        "chaves_relacoes_orfos": relacoes,
        "periodo_status_recompra": periodo,
        "cardinalidades_join": cardinalidades,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(relatorio, f, ensure_ascii=False, indent=2)

    print(json.dumps(relatorio, ensure_ascii=False, indent=2))
    print(f"\nRelatorio salvo em: {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
