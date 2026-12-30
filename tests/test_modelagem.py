"""Testes sintéticos da Fase 2 (sem depender de data/raw/)."""

import math

import numpy as np
import pandas as pd
import pytest

from ficamais.modelagem import (
    ALVO,
    CANDIDATOS_HIST_GB,
    COLUNAS_FEATURES,
    ID_CLIENTE,
    AgrupadorCategorias,
    BaselineConstante,
    BaselineSuavizado,
    CalibradorPlatt,
    OneHotCategorias,
    avaliar_regra_adocao,
    bootstrap_pareado_por_cliente,
    calcular_metricas,
    construir_preprocessador,
    criar_modelo_hist_gb,
    criar_modelo_logistico,
    log_loss_com_epsilon,
    metricas_orcamento,
    montar_particao,
    tabela_calibracao_decis,
    validar_folds,
)


def dados_features_sinteticos(n: int = 120, seed: int = 7, grupo: str = "incidente_observado"):
    rng = np.random.default_rng(seed)
    pedidos = rng.integers(1, 4, size=n)
    mercadorias = rng.uniform(10.0, 400.0, size=n)
    frete = rng.uniform(1.0, 60.0, size=n)
    pago = mercadorias + frete + rng.normal(0.0, 2.0, size=n)
    pago = np.maximum(pago, 0.0)
    recencia = rng.integers(0, 500, size=n)
    tenure = recencia + rng.integers(0, 500, size=n) + 1
    y = ((recencia < 180) & (rng.random(n) < 0.35)).astype(int)
    if y.sum() == 0:
        y[0] = 1
    if y.sum() == n:
        y[-1] = 0
    return pd.DataFrame(
        {
            ID_CLIENTE: [f"cliente_{i}" for i in range(n)],
            "pedidos_historico": pedidos,
            "valor_mercadorias_historico": mercadorias,
            "valor_frete_historico": frete,
            "valor_pago_historico": pago,
            "pedidos_entregues_historico": np.minimum(pedidos, rng.integers(0, 5, size=n)),
            "recencia_dias": recencia,
            "tenure_dias": tenure,
            "ticket_medio_mercadoria": mercadorias / pedidos,
            "frete_medio": frete / pedidos,
            "qtd_reviews_historico": rng.integers(0, 4, size=n),
            "compra_unica_ate_corte": pedidos == 1,
            "nota_media_historico": np.where(
                rng.random(n) < 0.35, np.nan, rng.uniform(1.0, 5.0, size=n)
            ),
            "atraso_medio_dias": np.where(
                rng.random(n) < 0.35, np.nan, rng.normal(0.0, 5.0, size=n)
            ),
            "entrega_no_prazo_media": np.where(
                rng.random(n) < 0.35, np.nan, rng.uniform(0.0, 1.0, size=n)
            ),
            "grupo_cliente": [grupo] * n,
            ALVO: y,
        }
    )


def test_folds_respeitam_maturidade_e_purga_antes_do_teste():
    metas_180 = validar_folds(180)
    metas_90 = validar_folds(90)
    assert len(metas_180) == 3
    assert len(metas_90) == 4
    assert [m["fold"] for m in metas_180] == ["A", "B", "final"]
    assert [m["fold"] for m in metas_90] == ["A", "B", "C", "final"]
    for meta in metas_180 + metas_90:
        assert meta["maturidade_ok"] is True
        assert meta["purga_treino_ok"] is True
        assert meta["purga_calibracao_ok"] is True
        assert meta["fim_max_desfecho_treino"] <= meta["teste_corte"]
        assert meta["fim_max_desfecho_calibracao"] <= meta["teste_corte"]

    fold_c_90 = next(m for m in metas_90 if m["fold"] == "C")
    assert fold_c_90["fim_max_desfecho_calibracao"] == "2018-04-01"
    assert fold_c_90["teste_corte"] == "2018-04-01"
    final_180 = next(m for m in metas_180 if m["fold"] == "final")
    assert final_180["fim_max_desfecho_calibracao"] == "2018-01-28"


def test_montar_particao_rejeita_corte_imaturo():
    snapshots = {pd.Timestamp("2018-07-01"): dados_features_sinteticos(5)}
    with pytest.raises(ValueError, match="imaturo"):
        montar_particao(snapshots, ["2018-07-01"], horizonte=90)


def test_preprocessamento_aprende_imputacao_escala_categorias_somente_no_treino():
    treino = dados_features_sinteticos(80, seed=11, grupo="incidente_observado")
    # Repete a categoria para ela não ser rara no treino.
    treino.loc[:39, "grupo_cliente"] = "prevalente"
    teste = dados_features_sinteticos(20, seed=99, grupo="categoria_nova")
    teste["pedidos_historico"] = 5000
    teste["valor_mercadorias_historico"] = 999999.0

    prep = construir_preprocessador()
    prep.fit(treino[COLUNAS_FEATURES], treino[ALVO])
    num_log = prep.named_transformers_["num_log"]
    imputer = num_log.named_steps["imputacao"]
    scaler = num_log.named_steps["escala"]
    mediana_aprendida = imputer.statistics_.copy()
    media_aprendida = scaler.mean_.copy()

    # A escala da primeira coluna log1p foi aprendida só com o treino.
    esperado = float(np.mean(np.log1p(treino["pedidos_historico"].to_numpy(dtype=float))))
    assert abs(media_aprendida[0] - esperado) < 1e-10

    transformado_teste = prep.transform(teste[COLUNAS_FEATURES])
    assert np.isfinite(transformado_teste).all()
    assert np.array_equal(imputer.statistics_, mediana_aprendida)
    assert np.array_equal(scaler.mean_, media_aprendida)


def test_categoria_rara_e_desconhecida_sao_explicitas():
    agrupador = AgrupadorCategorias(min_frequencia=2)
    treino = pd.DataFrame({"cat": ["A", "A", "B", "C", None]})
    agrupador.fit(treino)
    saida = agrupador.transform(pd.DataFrame({"cat": ["A", "B", "C", "NOVA", None]}))
    assert saida["cat"].tolist() == [
        "A",
        "__rara__",
        "__rara__",
        "__desconhecida__",
        "__ausente__",
    ]

    # Ausência não vista no treino é tratada como desconhecida.
    agrupador_sem_nulo = AgrupadorCategorias(min_frequencia=2)
    agrupador_sem_nulo.fit(pd.DataFrame({"cat": ["A", "A"]}))
    saida_nula = agrupador_sem_nulo.transform(pd.DataFrame({"cat": [None, "A"]}))
    assert saida_nula["cat"].tolist() == ["__desconhecida__", "A"]

    # One-hot mantém colunas explícitas para categorias rara/desconhecida/ausente.
    onehot = OneHotCategorias().fit(agrupador.transform(treino))
    nomes = list(onehot.get_feature_names_out())
    assert "cat=__rara__" in nomes
    assert "cat=__desconhecida__" in nomes
    assert "cat=__ausente__" in nomes
    matriz = onehot.transform(saida)
    assert matriz.shape == (5, len(nomes))
    assert matriz[:, nomes.index("cat=__desconhecida__")].tolist() == [0.0, 0.0, 0.0, 1.0, 0.0]
    assert matriz[:, nomes.index("cat=__rara__")].tolist() == [0.0, 1.0, 1.0, 0.0, 0.0]
    assert matriz[:, nomes.index("cat=__ausente__")].tolist() == [0.0, 0.0, 0.0, 0.0, 1.0]


def test_categoria_desconhecida_no_teste_nao_quebra_predicao():
    treino = dados_features_sinteticos(120, seed=3, grupo="incidente_observado")
    teste = dados_features_sinteticos(30, seed=4, grupo="categoria_inedita")
    for modelo in (
        criar_modelo_logistico(1.0),
        criar_modelo_hist_gb(CANDIDATOS_HIST_GB[0]["configuracao"]),
    ):
        modelo.fit(treino[COLUNAS_FEATURES], treino[ALVO])
        prob = modelo.predict_proba(teste[COLUNAS_FEATURES])[:, 1]
        assert prob.shape == (30,)
        assert np.isfinite(prob).all()
        assert (prob >= 0.0).all() and (prob <= 1.0).all()


def test_baseline_por_grupo_usa_suavizacao_e_fallback_global():
    treino = pd.DataFrame(
        {
            "recencia_dias": [10, 10, 10, 10, 50, 50, 50, 50],
            "pedidos_historico": [1, 1, 1, 1, 1, 1, 1, 1],
            ALVO: [1, 0, 0, 0, 1, 1, 0, 0],
        }
    )
    alpha = 50.0
    baseline = BaselineSuavizado("recencia", alpha=alpha).fit(treino)
    p_global = 3.0 / 8.0
    assert abs(baseline.p_global_ - p_global) < 1e-12
    esperado_0_30 = (1.0 + alpha * p_global) / (4.0 + alpha)
    esperado_31_90 = (2.0 + alpha * p_global) / (4.0 + alpha)
    teste = pd.DataFrame(
        {
            "recencia_dias": [10, 50, 500],
            "pedidos_historico": [1, 1, 1],
        }
    )
    probs = baseline.predict_proba(teste)
    assert abs(probs[0] - esperado_0_30) < 1e-12
    assert abs(probs[1] - esperado_31_90) < 1e-12
    assert abs(probs[2] - p_global) < 1e-12  # grupo >365 ausente no treino

    constante = BaselineConstante().fit(treino)
    assert np.allclose(constante.predict_proba(teste), p_global)


def test_metricas_ranking_brier_lift_precisao_recall_calculados_a_mao():
    y = [1, 0, 0, 1]
    p = [0.9, 0.8, 0.2, 0.1]
    metricas = calcular_metricas(y, p, p_constante_treino=0.5)

    assert metricas["pr_auc"] == pytest.approx(0.75)
    assert metricas["roc_auc"] == pytest.approx(0.5)
    assert metricas["brier"] == pytest.approx(0.375)
    assert metricas["brier_constante"] == pytest.approx(0.25)
    assert metricas["brier_skill"] == pytest.approx(-0.5)
    assert metricas["log_loss"] == pytest.approx(1.060126, abs=1e-5)
    assert metricas["prevalencia"] == pytest.approx(0.5)
    assert metricas["probabilidade_media"] == pytest.approx(0.5)
    assert metricas["razao_observado_esperado"] == pytest.approx(1.0)

    orcamento = metricas_orcamento(y, p, fracoes=(0.25, 0.5))
    assert orcamento[0]["n_contatados"] == 1
    assert orcamento[0]["positivos_no_top"] == 1
    assert orcamento[0]["precisao"] == pytest.approx(1.0)
    assert orcamento[0]["recall"] == pytest.approx(0.5)
    assert orcamento[0]["lift"] == pytest.approx(2.0)
    assert orcamento[1]["n_contatados"] == 2
    assert orcamento[1]["precisao"] == pytest.approx(0.5)
    assert orcamento[1]["recall"] == pytest.approx(0.5)
    assert orcamento[1]["lift"] == pytest.approx(1.0)

    default = metricas_orcamento(y, p)
    assert [linha["orcamento"] for linha in default] == [0.01, 0.05, 0.10]
    assert all(linha["n_contatados"] == 1 for linha in default)


def test_log_loss_epsilon_e_protecao_numerica():
    # Erros extremos são limitados pelo epsilon documentado.
    valor = log_loss_com_epsilon([1, 0], [0.0, 1.0], epsilon=1e-6)
    assert valor == pytest.approx(-math.log(1e-6), rel=1e-9)
    # Acertos extremos continuam com perda próxima de zero.
    assert log_loss_com_epsilon([0, 1], [0.0, 1.0], epsilon=1e-6) < 1e-5
    # O epsilon padrão fica registrado e evita log(0).
    assert math.isfinite(log_loss_com_epsilon([1, 0], [0.0, 1.0]))


def test_platt_produz_probabilidades_validas_e_nao_usa_teste():
    p_cal = np.linspace(0.02, 0.8, 40)
    y_cal = (p_cal > 0.35).astype(int)
    calibrador = CalibradorPlatt().fit(p_cal, y_cal)
    p_teste = np.array([0.01, 0.2, 0.5, 0.99])
    antes = calibrador.predict_proba(p_teste)
    assert np.isfinite(antes).all()
    assert (antes >= 0.0).all() and (antes <= 1.0).all()
    assert calibrador.coeficiente_ > 0.0

    # Previsões não mudam se dados de teste (não passados ao fit) mudarem.
    outro_teste = np.array([0.99, 0.01, 0.5, 0.2])
    depois = calibrador.predict_proba(outro_teste)
    assert np.allclose(calibrador.predict_proba(p_teste), antes)
    assert not np.allclose(depois, antes)
    # Coeficientes são os ajustados apenas no conjunto de calibração.
    assert np.isclose(calibrador.intercepto_, calibrador.modelo_.intercept_[0])


def test_bootstrap_pareado_e_deterministico_com_seed_fixa():
    clientes = np.array(["a", "a", "b", "c", "d", "e", "f", "g"])
    y = np.array([1, 0, 0, 1, 0, 1, 0, 0])
    p_modelo = np.array([0.8, 0.4, 0.3, 0.7, 0.2, 0.9, 0.1, 0.5])
    p_base = np.array([0.6, 0.5, 0.4, 0.6, 0.3, 0.7, 0.2, 0.5])
    r1 = bootstrap_pareado_por_cliente(y, p_modelo, p_base, clientes, n_reamostragens=40, seed=123)
    r2 = bootstrap_pareado_por_cliente(y, p_modelo, p_base, clientes, n_reamostragens=40, seed=123)
    assert r1 == r2
    assert r1["n_reamostragens"] == 40
    assert r1["seed"] == 123
    assert r1["n_clientes"] == 7
    for chave in ("pr_auc_diferenca", "brier_diferenca"):
        assert r1[chave]["ic95_inf"] <= r1[chave]["ic95_sup"]


def test_regra_de_adocao_aceita_e_rejeita_cenarios_previstos():
    aceito = avaliar_regra_adocao(
        pr_auc_modelo_selecao_media=0.05,
        pr_auc_baseline_selecao_media=0.03,
        pr_auc_diferenca_final=0.01,
        pr_auc_diferenca_ic95_inf=0.001,
        brier_modelo_final=0.08,
        brier_baseline_final=0.09,
        razao_obs_esp_final=1.0,
    )
    assert aceito["todos_atendidos"] is True
    assert aceito["decisao"] == "modelo_adotado"
    assert all(aceito["criterios"].values())

    rejeicoes = [
        (0.05, 0.05, 0.01, 0.001, 0.08, 0.09, 1.0),  # seleção não supera
        (0.05, 0.03, 0.01, 0.0, 0.08, 0.09, 1.0),  # IC inferior não > 0
        (0.05, 0.03, -0.01, 0.001, 0.08, 0.09, 1.0),  # diferença final negativa
        (0.05, 0.03, 0.01, 0.001, 0.10, 0.09, 1.0),  # Brier pior
        (0.05, 0.03, 0.01, 0.001, 0.08, 0.09, 0.79),  # razão calibração baixa
        (0.05, 0.03, 0.01, 0.001, 0.08, 0.09, 1.26),  # razão calibração alta
    ]
    for argumentos in rejeicoes:
        resultado = avaliar_regra_adocao(*argumentos)
        assert resultado["todos_atendidos"] is False
        assert resultado["decisao"] == "baseline_vencedor"

    limites = avaliar_regra_adocao(0.05, 0.03, 0.01, 0.001, 0.08, 0.09, 1.25)
    assert limites["decisao"] == "modelo_adotado"
    limites_inf = avaliar_regra_adocao(0.05, 0.03, 0.01, 0.001, 0.08, 0.09, 0.80)
    assert limites_inf["decisao"] == "modelo_adotado"


def test_tabela_calibracao_decis_tem_n_e_razao_consistentes():
    rng = np.random.default_rng(5)
    p = rng.uniform(0.0, 1.0, size=200)
    y = (rng.random(200) < p).astype(int)
    linhas = tabela_calibracao_decis(y, p, n_faixas=10)
    assert len(linhas) == 10
    assert sum(linha["n"] for linha in linhas) == 200
    assert sum(linha["positivos"] for linha in linhas) == int(y.sum())
    for linha in linhas:
        assert linha["probabilidade_media_prevista"] >= 0.0
        if linha["probabilidade_media_prevista"] > 0.0:
            esperado = linha["prevalencia_observada"] / linha["probabilidade_media_prevista"]
            assert linha["razao_observado_esperado"] == pytest.approx(esperado)
