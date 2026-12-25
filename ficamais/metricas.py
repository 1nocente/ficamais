import math
from collections.abc import Iterable, Sequence


def _validar_k(k: int) -> None:
    if k <= 0:
        raise ValueError("k deve ser positivo")


def recall_em_k(recomendados: Sequence[object], relevantes: Iterable[object], k: int) -> float:
    _validar_k(k)
    relevantes_set = set(relevantes)
    if not relevantes_set:
        return 0.0
    acertos = len(set(recomendados[:k]) & relevantes_set)
    return acertos / len(relevantes_set)


def ndcg_em_k(recomendados: Sequence[object], relevantes: Iterable[object], k: int) -> float:
    _validar_k(k)
    relevantes_set = set(relevantes)
    if not relevantes_set:
        return 0.0
    dcg = sum(
        1.0 / math.log2(posicao + 2)
        for posicao, item in enumerate(recomendados[:k])
        if item in relevantes_set
    )
    ideal = sum(
        1.0 / math.log2(posicao + 2)
        for posicao in range(min(k, len(relevantes_set)))
    )
    return dcg / ideal if ideal else 0.0


def cobertura(recomendacoes: Iterable[Iterable[object]], catalogo: Iterable[object]) -> float:
    catalogo_set = set(catalogo)
    if not catalogo_set:
        return 0.0
    recomendados = set()
    for lista in recomendacoes:
        recomendados.update(lista)
    return len(recomendados & catalogo_set) / len(catalogo_set)


def brier_score(rotulos: Sequence[int], probabilidades: Sequence[float]) -> float:
    if len(rotulos) != len(probabilidades) or not rotulos:
        raise ValueError("rotulos e probabilidades devem ter o mesmo tamanho positivo")
    if any(p < 0 or p > 1 for p in probabilidades):
        raise ValueError("probabilidades devem estar entre 0 e 1")
    return sum((float(y) - float(p)) ** 2 for y, p in zip(rotulos, probabilidades)) / len(rotulos)


def tabela_calibracao(
    rotulos: Sequence[int],
    probabilidades: Sequence[float],
    n_faixas: int = 10,
) -> list[dict[str, float | int]]:
    if len(rotulos) != len(probabilidades) or not rotulos:
        raise ValueError("rotulos e probabilidades devem ter o mesmo tamanho positivo")
    if n_faixas <= 0:
        raise ValueError("n_faixas deve ser positivo")

    faixas: list[dict[str, float | int]] = []
    for indice in range(n_faixas):
        inferior = indice / n_faixas
        superior = (indice + 1) / n_faixas
        pares = [
            (y, p)
            for y, p in zip(rotulos, probabilidades)
            if inferior <= p < superior or (indice == n_faixas - 1 and p == 1.0)
        ]
        if not pares:
            continue
        faixas.append(
            {
                "faixa_inferior": inferior,
                "faixa_superior": superior,
                "n": len(pares),
                "probabilidade_media": sum(p for _, p in pares) / len(pares),
                "taxa_observada": sum(y for y, _ in pares) / len(pares),
            }
        )
    return faixas
