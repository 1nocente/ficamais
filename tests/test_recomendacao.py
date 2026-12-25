import pandas as pd

from ficamais.recomendacao import baseline_popularidade, recomendar_categorias


def test_baseline_popularidade_e_afinidade():
    itens = pd.DataFrame({"categoria": ["casa", "casa", "beleza", "esporte"]})
    assert baseline_popularidade(itens, k=2) == ["casa", "beleza"]

    recomendacoes = recomendar_categorias(
        ["beleza", "beleza", "casa"],
        ["casa", "beleza", "esporte"],
        k=2,
    )
    assert recomendacoes[0]["categoria"] == "beleza"
    assert recomendacoes[0]["motivo"] == "afinidade com compras anteriores"
