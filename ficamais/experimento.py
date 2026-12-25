import math
from statistics import NormalDist


def tamanho_amostra_duas_proporcoes(
    taxa_controle: float,
    efeito_absoluto: float,
    alfa: float = 0.05,
    poder: float = 0.80,
) -> int:
    """Amostra por grupo para detectar efeito absoluto em taxa binária."""
    if not 0 < taxa_controle < 1:
        raise ValueError("taxa_controle deve estar entre 0 e 1")
    taxa_tratamento = taxa_controle + efeito_absoluto
    if not 0 < taxa_tratamento < 1:
        raise ValueError("taxa_controle + efeito_absoluto deve estar entre 0 e 1")
    if efeito_absoluto == 0:
        raise ValueError("efeito_absoluto não pode ser zero")
    if not 0 < alfa < 1 or not 0 < poder < 1:
        raise ValueError("alfa e poder devem estar entre 0 e 1")

    normal = NormalDist()
    z_alfa = normal.inv_cdf(1 - alfa / 2)
    z_poder = normal.inv_cdf(poder)
    taxa_media = (taxa_controle + taxa_tratamento) / 2
    numerador = (
        z_alfa * math.sqrt(2 * taxa_media * (1 - taxa_media))
        + z_poder
        * math.sqrt(
            taxa_controle * (1 - taxa_controle)
            + taxa_tratamento * (1 - taxa_tratamento)
        )
    ) ** 2
    return math.ceil(numerador / (efeito_absoluto**2))


def desenho_teste_ab(
    taxa_controle: float,
    efeito_minimo: float,
    alfa: float = 0.05,
    poder: float = 0.80,
    desvio_contribuicao: float | None = None,
    efeito_medio_contribuicao: float | None = None,
) -> dict[str, object]:
    n_recompra = tamanho_amostra_duas_proporcoes(taxa_controle, efeito_minimo, alfa, poder)
    n_contribuicao = None
    if desvio_contribuicao is not None or efeito_medio_contribuicao is not None:
        if desvio_contribuicao is None or efeito_medio_contribuicao is None:
            raise ValueError(
                "desvio_contribuicao e efeito_medio_contribuicao devem vir juntos"
            )
        n_contribuicao = tamanho_amostra_contribuicao(
            desvio_contribuicao, efeito_medio_contribuicao, alfa, poder
        )
    n_por_grupo = max(n_recompra, n_contribuicao or 0)
    return {
        "unidade_randomizacao": "cliente",
        "grupos": ["controle_sem_incentivo", "politica_ficamais"],
        "metrica_primaria": "contribuicao_incremental_por_cliente_elegivel",
        "metricas_secundarias": ["recompra_90d", "recompra_180d", "ticket_segunda_compra"],
        "guardrails": [
            "descadastro",
            "reclamacao",
            "abuso_de_cupom",
            "devolucao",
            "margem_negativa",
        ],
        "taxa_controle_assumida": taxa_controle,
        "efeito_minimo_absoluto": efeito_minimo,
        "alfa": alfa,
        "poder": poder,
        "n_por_grupo_recompra": n_recompra,
        "n_por_grupo_contribuicao": n_contribuicao,
        "n_por_grupo": n_por_grupo,
        "n_total": 2 * n_por_grupo,
        "observacao_dimensionamento": (
            "Confirmar contribuição por simulação/bootstrap; aproximação normal é inicial."
        ),
    }



def tamanho_amostra_contribuicao(
    desvio_contribuicao: float,
    efeito_medio_minimo: float,
    alfa: float = 0.05,
    poder: float = 0.80,
) -> int:
    """Amostra por grupo para efeito médio em contribuição, aproximação normal.

    Contribuição por cliente costuma ser assimétrica e cheia de zeros; este
    cálculo é ponto de partida. O desenho final deve confirmar por simulação
    ou bootstrap da distribuição histórica.
    """
    if desvio_contribuicao <= 0:
        raise ValueError("desvio_contribuicao deve ser positivo")
    if efeito_medio_minimo == 0:
        raise ValueError("efeito_medio_minimo não pode ser zero")
    if not 0 < alfa < 1 or not 0 < poder < 1:
        raise ValueError("alfa e poder devem estar entre 0 e 1")
    normal = NormalDist()
    z = normal.inv_cdf(1 - alfa / 2) + normal.inv_cdf(poder)
    return math.ceil(2 * (z * desvio_contribuicao / abs(efeito_medio_minimo)) ** 2)
