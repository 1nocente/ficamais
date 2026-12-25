from ficamais.metricas import (
    brier_score,
    cobertura,
    ndcg_em_k,
    recall_em_k,
    tabela_calibracao,
)


def test_metricas_de_ranking():
    recomendados = ["a", "b", "c", "d"]
    relevantes = {"b", "d", "e"}
    assert recall_em_k(recomendados, relevantes, k=2) == 1 / 3
    assert 0 < ndcg_em_k(recomendados, relevantes, k=4) < 1
    assert cobertura([["a", "b"], ["b", "c"]], ["a", "b", "c", "d"]) == 0.75


def test_brier_e_calibracao():
    rotulos = [0, 1, 1, 0]
    probabilidades = [0.1, 0.9, 0.8, 0.2]
    assert brier_score(rotulos, probabilidades) < 0.05
    tabela = tabela_calibracao(rotulos, probabilidades, n_faixas=2)
    assert sum(linha["n"] for linha in tabela) == 4
