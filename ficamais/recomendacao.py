from collections import Counter
from collections.abc import Iterable, Sequence

import pandas as pd


def baseline_popularidade(
    itens: pd.DataFrame,
    coluna_item: str = "categoria",
    k: int = 10,
    excluir: Iterable[object] | None = None,
) -> list[object]:
    if k <= 0:
        raise ValueError("k deve ser positivo")
    if coluna_item not in itens.columns:
        raise ValueError(f"itens: coluna faltante: {coluna_item}")
    excluir_set = set(excluir or [])
    contagem = itens.loc[~itens[coluna_item].isin(excluir_set), coluna_item].value_counts()
    return contagem.head(k).index.tolist()


def recomendar_categorias(
    historico_cliente: Sequence[object],
    popularidade: Sequence[object],
    k: int = 5,
    peso_afinidade: float = 0.7,
) -> list[dict[str, object]]:
    """Baseline explicável: afinidade do cliente + popularidade como fallback."""
    if k <= 0:
        raise ValueError("k deve ser positivo")
    if not 0 <= peso_afinidade <= 1:
        raise ValueError("peso_afinidade deve estar entre 0 e 1")

    contagem = Counter(historico_cliente)
    total = sum(contagem.values())
    candidatos = list(dict.fromkeys([*contagem.keys(), *popularidade]))
    posicao_popularidade = {item: indice for indice, item in enumerate(popularidade)}
    maior_posicao = max(len(popularidade), 1)

    recomendacoes = []
    for item in candidatos:
        afinidade = contagem[item] / total if total else 0.0
        if item in posicao_popularidade:
            score_popularidade = 1.0 - (posicao_popularidade[item] / maior_posicao)
        else:
            score_popularidade = 0.0
        score = peso_afinidade * afinidade + (1 - peso_afinidade) * score_popularidade
        motivo = "afinidade com compras anteriores" if contagem[item] else "popularidade da loja"
        recomendacoes.append({"categoria": item, "score": round(score, 6), "motivo": motivo})

    return sorted(recomendacoes, key=lambda linha: linha["score"], reverse=True)[:k]
