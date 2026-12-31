"""Recomendação de categoria da próxima compra (Fase 4 do FicaMais).

Métodos transparentes avaliados em folds temporais de 180 dias:
baselines de popularidade, repetição e transição, e candidatos
item-item por cosseno e fatoração implícita com TruncatedSVD.
Nenhuma estatística usa pedidos posteriores ao corte de teste;
o alvo é o conjunto de categorias em (corte, corte + 180 dias].
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

HORIZONTE_DIAS = 180
KS = (1, 3, 5, 10)
ALPHA_TRANSICAO = 10.0


def historico_e_alvo(
    fato: pd.DataFrame, corte: pd.Timestamp, horizonte: int = HORIZONTE_DIAS
) -> tuple[dict[str, list[str]], dict[str, set[str]], dict[str, str]]:
    """Histórico (<= corte) e alvo ((corte, corte+horizonte]) por cliente.

    Retorna (contagens de categorias do histórico, categorias do alvo,
    última categoria comprada até o corte).
    """
    elegivel = fato[fato["eh_elegivel_principal"]]
    passado = elegivel[elegivel["order_purchase_timestamp"] <= corte]
    futuro = elegivel[
        (elegivel["order_purchase_timestamp"] > corte)
        & (elegivel["order_purchase_timestamp"] <= corte + pd.Timedelta(days=horizonte))
    ]
    historico: dict[str, Counter] = defaultdict(Counter)
    ultima: dict[str, tuple[pd.Timestamp, str]] = {}
    for cliente, ts, categorias in zip(
        passado["customer_unique_id"],
        passado["order_purchase_timestamp"],
        passado["categorias_pedido"],
        strict=True,
    ):
        for categoria in categorias or []:
            historico[cliente][categoria] += 1
            if cliente not in ultima or ts >= ultima[cliente][0]:
                ultima[cliente] = (ts, categoria)
    alvo: dict[str, set[str]] = defaultdict(set)
    for cliente, categorias in zip(
        futuro["customer_unique_id"], futuro["categorias_pedido"], strict=True
    ):
        alvo[cliente].update(categorias or [])
    return (
        {c: dict(v) for c, v in historico.items()},
        dict(alvo),
        {c: v[1] for c, v in ultima.items()},
    )


def popularidade(historico: dict[str, dict[str, int]]) -> list[str]:
    """Categorias ordenadas por frequência no histórico (treino)."""
    total: Counter = Counter()
    for contagens in historico.values():
        total.update(contagens)
    return [c for c, _ in total.most_common()]


def transicoes(
    fato: pd.DataFrame, corte: pd.Timestamp
) -> dict[str, Counter]:
    """Contagem de categoria seguinte por categoria, só até o corte."""
    elegivel = fato[
        fato["eh_elegivel_principal"]
        & (fato["order_purchase_timestamp"] <= corte)
    ].sort_values(["customer_unique_id", "order_purchase_timestamp"])
    contagem: dict[str, Counter] = defaultdict(Counter)
    anterior: dict[str, str] = {}
    for cliente, categorias in zip(
        elegivel["customer_unique_id"], elegivel["categorias_pedido"], strict=True
    ):
        for categoria in categorias or []:
            if cliente in anterior:
                contagem[anterior[cliente]][categoria] += 1
            anterior[cliente] = categoria
    return dict(contagem)


def recomendar_popularidade(pop: list[str], k: int = 10) -> list[str]:
    return pop[:k]


def recomendar_repeticao(
    contagens: dict[str, int], pop: list[str], k: int = 10
) -> list[str]:
    proprias = [c for c, _ in Counter(contagens).most_common()]
    return (proprias + [c for c in pop if c not in contagens])[:k]


def recomendar_transicao(
    ultima: str | None,
    contagem: dict[str, Counter],
    pop: list[str],
    k: int = 10,
    alpha: float = ALPHA_TRANSICAO,
) -> tuple[list[str], bool]:
    """P(seguinte | última) suavizada em direção à popularidade.

    Retorna (lista, usou_fallback). Fallback quando não há última
    categoria ou nenhuma transição observada a partir dela.
    """
    if ultima is None or ultima not in contagem or not contagem[ultima]:
        return pop[:k], True
    total_pop = sum(1 for _ in pop)
    peso_pop = {c: (total_pop - i) / total_pop for i, c in enumerate(pop)}
    observadas = contagem[ultima]
    n = sum(observadas.values())
    escores = {
        c: (observadas.get(c, 0) + alpha * peso_pop.get(c, 0.0)) / (n + alpha)
        for c in pop
    }
    ordenadas = sorted(pop, key=lambda c: escores[c], reverse=True)
    return ordenadas[:k], False


def matriz_cliente_categoria(
    historico: dict[str, dict[str, int]], categorias: list[str]
) -> tuple[list[str], sparse.csr_matrix]:
    clientes = sorted(historico)
    indice = {c: i for i, c in enumerate(categorias)}
    linhas, colunas, valores = [], [], []
    for i, cliente in enumerate(clientes):
        for categoria, n in historico[cliente].items():
            if categoria in indice:
                linhas.append(i)
                colunas.append(indice[categoria])
                valores.append(float(n))
    matriz = sparse.csr_matrix(
        (valores, (linhas, colunas)), shape=(len(clientes), len(categorias))
    )
    return clientes, matriz


def escores_item_item(
    historico: dict[str, dict[str, int]], categorias: list[str]
) -> tuple[list[str], np.ndarray]:
    """Similaridade cosseno categoria×categoria sobre coocorrência."""
    clientes, matriz = matriz_cliente_categoria(historico, categorias)
    binaria = (matriz > 0).astype(float)
    coocorrencia = (binaria.T @ binaria).toarray()
    normas = np.sqrt(np.diag(coocorrencia))
    normas[normas == 0] = 1.0
    similaridade = coocorrencia / np.outer(normas, normas)
    np.fill_diagonal(similaridade, 0.0)
    return clientes, matriz.toarray() @ similaridade


def escores_svd(
    historico: dict[str, dict[str, int]],
    categorias: list[str],
    n_componentes: int = 20,
    seed: int = 42,
) -> tuple[list[str], np.ndarray]:
    """Fatoração implícita: TruncatedSVD sobre log1p das contagens."""
    clientes, matriz = matriz_cliente_categoria(historico, categorias)
    log_matriz = matriz.copy()
    log_matriz.data = np.log1p(log_matriz.data)
    componentes = min(n_componentes, min(log_matriz.shape) - 1)
    svd = TruncatedSVD(n_components=componentes, random_state=seed)
    fatores_cliente = svd.fit_transform(log_matriz)
    return clientes, fatores_cliente @ svd.components_


def top_k_por_escore(
    escores: np.ndarray,
    clientes: list[str],
    categorias: list[str],
    pop: list[str],
    k: int = 10,
    excluir_compradas: dict[str, dict[str, int]] | None = None,
) -> dict[str, list[str]]:
    """Top-k por cliente; escore zero/negativo cai para popularidade."""
    resultado: dict[str, list[str]] = {}
    for i, cliente in enumerate(clientes):
        ordem = np.argsort(-escores[i])
        lista = [categorias[j] for j in ordem if escores[i][j] > 0]
        if excluir_compradas is not None:
            compradas = excluir_compradas.get(cliente, {})
            lista = [c for c in lista if c not in compradas]
            lista += [c for c in pop if c not in compradas and c not in lista]
        else:
            lista += [c for c in pop if c not in lista]
        resultado[cliente] = lista[:k]
    return resultado


def metricas_cliente(
    recomendadas: list[str], relevantes: set[str], ks: tuple[int, ...] = KS
) -> dict[str, float]:
    """Recall/Precision/NDCG/HitRate por K e MAP@10 de um cliente."""
    saida: dict[str, float] = {}
    if not relevantes:
        return saida
    acertos = [1 if c in relevantes else 0 for c in recomendadas]
    for k in ks:
        topo = acertos[:k]
        saida[f"recall@{k}"] = sum(topo) / len(relevantes)
        saida[f"precision@{k}"] = sum(topo) / k
        saida[f"hitrate@{k}"] = 1.0 if sum(topo) > 0 else 0.0
        dcg = sum(a / math.log2(i + 2) for i, a in enumerate(topo))
        ideal = sum(
            1 / math.log2(i + 2) for i in range(min(k, len(relevantes)))
        )
        saida[f"ndcg@{k}"] = dcg / ideal if ideal > 0 else 0.0
    precisões = []
    acumulado = 0
    for i, acerto in enumerate(acertos[:10]):
        acumulado += acerto
        if acerto:
            precisões.append(acumulado / (i + 1))
    saida["map@10"] = sum(precisões) / len(relevantes)
    return saida


def avaliar(
    recomendacoes: dict[str, list[str]],
    alvo: dict[str, set[str]],
    populacao: list[str],
    pop: list[str],
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Métricas médias sobre quem recomprou + cobertura/novidade top-10."""
    por_cliente: dict[str, dict[str, float]] = {}
    for cliente in populacao:
        relevantes = alvo.get(cliente, set())
        if relevantes:
            por_cliente[cliente] = metricas_cliente(
                recomendacoes.get(cliente, pop[:10]), relevantes
            )
    medias: dict[str, float] = {}
    if por_cliente:
        chaves = next(iter(por_cliente.values())).keys()
        for chave in chaves:
            medias[chave] = float(
                np.mean([m[chave] for m in por_cliente.values()])
            )
    recomendadas_todas = [
        c
        for cliente in populacao
        for c in recomendacoes.get(cliente, pop[:10])[:10]
    ]
    medias["cobertura_top10"] = (
        len(set(recomendadas_todas)) / len(pop) if pop else 0.0
    )
    posicao = {c: i + 1 for i, c in enumerate(pop)}
    medias["novidade_media"] = (
        float(np.mean([math.log2(posicao[c] + 1) for c in recomendadas_todas]))
        if recomendadas_todas
        else 0.0
    )
    medias["n_recompradores"] = float(len(por_cliente))
    medias["n_populacao"] = float(len(populacao))
    return medias, por_cliente


def bootstrap_diferenca(
    por_cliente_a: dict[str, dict[str, float]],
    por_cliente_b: dict[str, dict[str, float]],
    metrica: str,
    n_repeticoes: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """IC95 pareado por cliente da diferença média A - B."""
    clientes = sorted(set(por_cliente_a) & set(por_cliente_b))
    diferencas = np.array(
        [por_cliente_a[c][metrica] - por_cliente_b[c][metrica] for c in clientes]
    )
    rng = np.random.default_rng(seed)
    medias = np.array(
        [
            diferencas[rng.integers(0, len(diferencas), len(diferencas))].mean()
            for _ in range(n_repeticoes)
        ]
    )
    return {
        "diferenca_media": float(diferencas.mean()),
        "ic95_inf": float(np.percentile(medias, 2.5)),
        "ic95_sup": float(np.percentile(medias, 97.5)),
        "n_clientes": float(len(clientes)),
        "n_repeticoes": float(n_repeticoes),
    }


def baseline_popularidade(itens: pd.DataFrame, k: int = 10) -> list[str]:
    """Compatibilidade com o scaffold: categorias mais frequentes."""
    return itens["categoria"].value_counts().head(k).index.tolist()


def recomendar_categorias(
    historico_cliente: list[str], populares: list[str], k: int = 10
) -> list[dict[str, str]]:
    """Compatibilidade com o scaffold: repetição com motivo declarado."""
    contagens = Counter(historico_cliente)
    lista = recomendar_repeticao(dict(contagens), populares, k=k)
    return [
        {
            "categoria": categoria,
            "motivo": (
                "afinidade com compras anteriores"
                if categoria in contagens
                else "popularidade"
            ),
        }
        for categoria in lista
    ]
