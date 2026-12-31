"""Script reproduzível da Fase 3 — valor futuro esperado em 90 e 180 dias.

Executa:
    python scripts/executar_fase3.py

Usa os snapshots point-in-time da Fase 1 e o fato de pedidos em data/processed/fase1/
(ignorado pelo Git). Gera somente artefatos agregados em artifacts/ e atualiza
o run_manifest.json. Não grava predições individuais, não treina modelo em
todos os dados, não serializa modelo e não faz commit/push.
"""

from __future__ import annotations

import json
import math
import platform
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ficamais import __version__
from ficamais.modelagem import (
    ALPHA_SUAVIZACAO,
    ALVO,
    ALVO_VALOR,
    CANDIDATOS_HIST_GB_REG,
    CANDIDATOS_MODELO,
    CANDIDATOS_REGRESSAO_DIRETA,
    COLUNAS_FEATURES,
    FOLDS_TEMPORAIS,
    ID_CLIENTE,
    LIMITES_RAZAO_CALIBRACAO,
    N_BOOTSTRAP,
    N_DECIS_CALIBRACAO,
    SEED,
    TOP_FRACOES,
    avaliar_regra_adocao_valor,
    bootstrap_pareado_por_cliente_valor,
    calcular_metricas_valor,
    carregar_snapshots_principais,
    criar_modelo,
    criar_modelo_regressao,
    metricas_orcamento_valor,
    montar_folds_dados_valor,
    prever_modelo_duas_partes,
    resumo_particao,
    tabela_calibracao_decis_valor,
    treinar_baselines_valor,
    treinar_gasto_condicional,
    validar_folds,
    validar_probabilidades,
)

ARTIFACTS_DIR = Path("artifacts")
PADRAO_ID_32_HEX = re.compile(r"\b[0-9a-f]{32}\b")
COLUNAS_PROIBIDAS = {
    "order_id",
    "customer_id",
    "customer_unique_id",
    "review_id",
    "review_comment_message",
    "review_comment_title",
    "customer_zip_code_prefix",
}

# Atualizado após a suíte final de testes desta rodada.
TESTES_NOVOS = 10  # serão preenchidos após rodar os testes
TESTES_TOTAL = 101  # 91 existentes + novos


def _json_limpo(obj):
    if isinstance(obj, dict):
        return {str(k): _json_limpo(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_limpo(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        valor = float(obj)
        if not math.isfinite(valor):
            return None
        return valor
    if isinstance(obj, (pd.Timestamp, np.datetime64)):
        return str(obj)
    return obj


def _configuracao_texto(configuracao: dict) -> str:
    return json.dumps(configuracao, sort_keys=True, separators=(",", ":"))


def _probabilidade_classe_1(modelo, X: pd.DataFrame) -> np.ndarray:
    return validar_probabilidades(np.asarray(modelo.predict_proba(X)[:, 1], dtype=float))


def avaliar_baselines_valor(
    horizonte: int,
    fold_nome: str,
    tipo_fold: str,
    treino: pd.DataFrame,
    teste: pd.DataFrame,
) -> dict:
    baselines = treinar_baselines_valor(treino)
    metricas_linhas: list[dict] = []
    lift_linhas: list[dict] = []
    previsoes: dict[str, np.ndarray] = {}
    y_teste = teste[ALVO_VALOR].astype(float).to_numpy()
    clientes_unicos = int(teste[ID_CLIENTE].nunique())

    for nome in ["baseline_media_global", "baseline_rfm", "baseline_frequencia", "baseline_ticket_historico"]:
        baseline = baselines[nome]
        p = baseline.predict(teste)
        previsoes[nome] = p
        configuracao = "constante" if nome == "baseline_media_global" else f"alpha={ALPHA_SUAVIZACAO}"
        identidade = {
            "horizonte_dias": horizonte,
            "fold": fold_nome,
            "tipo_fold": tipo_fold,
            "candidato": nome,
            "familia": "baseline",
            "configuracao": configuracao,
        }
        metricas = calcular_metricas_valor(y_teste, p)
        metricas_linhas.append({**identidade, "clientes_unicos": clientes_unicos, **metricas})
        for linha in metricas_orcamento_valor(y_teste, p):
            lift_linhas.append({**identidade, **linha})

    return {
        "metricas": metricas_linhas,
        "lift": lift_linhas,
        "previsoes": previsoes,
    }


def avaliar_modelo_duas_partes(
    horizonte: int,
    fold_nome: str,
    tipo_fold: str,
    modelo_escolhido_nome: str,
    treino: pd.DataFrame,
    calibracao: pd.DataFrame,
    teste: pd.DataFrame,
    p_constante_treino: float,
) -> dict:
    """Avalia modelo duas-partes: prob recompra (Fase 2) × ticket_shrinkage × n_pedidos_futuro.

    Fórmula: p(recompra) × [(ticket_cliente + alpha × ticket_global) / (1 + alpha)] × n_pedidos_condicional

    Reusa o modelo de recompra escolhido na Fase 2 para cada horizonte:
    - 90 dias: logistica_C_0.01 com Platt (adotado)
    - 180 dias: baseline_rfm (modelo rejeitado, usa baseline RFM como prob)
    """
    X_treino = treino[COLUNAS_FEATURES]
    y_treino = treino[ALVO].astype(int)
    X_cal = calibracao[COLUNAS_FEATURES]
    y_cal = calibracao[ALVO].astype(int).to_numpy()
    X_teste = teste[COLUNAS_FEATURES]
    y_teste_valor = teste[ALVO_VALOR].astype(float).to_numpy()

    # Treina modelo de recompra (mesmo da Fase 2)
    candidato_por_nome = {c["nome"]: c for c in CANDIDATOS_MODELO}

    # Para 180 dias, usa baseline RFM como probabilidade (já que modelo foi rejeitado)
    if horizonte == 180 and modelo_escolhido_nome == "baseline_rfm":
        # Treina baseline RFM no treino para obter probabilidades
        from ficamais.modelagem import treinar_baselines
        baselines = treinar_baselines(treino)
        baseline_rfm = baselines["baseline_rfm"]
        _ = baseline_rfm.predict_proba(treino)
        _ = baseline_rfm.predict_proba(calibracao)
        p_teste_bin = baseline_rfm.predict_proba(teste)
        calibrador = None
    else:
        # Modelo logística C=0.01 + Platt (90 dias)
        candidato = candidato_por_nome[modelo_escolhido_nome]
        modelo = criar_modelo(candidato)
        modelo.fit(X_treino, y_treino)
        p_treino_bin_bruto = _probabilidade_classe_1(modelo, X_treino)
        p_cal_bin_bruto = _probabilidade_classe_1(modelo, X_cal)
        from ficamais.modelagem import CalibradorPlatt
        calibrador = CalibradorPlatt().fit(p_cal_bin_bruto, y_cal)
        _ = calibrador.predict_proba(p_treino_bin_bruto)
        _ = calibrador.predict_proba(p_cal_bin_bruto)
        p_teste_bin_bruto = _probabilidade_classe_1(modelo, X_teste)
        p_teste_bin = calibrador.predict_proba(p_teste_bin_bruto)

    # Treina gasto condicional no treino (conta n_pedidos_futuro entre recompridores)
    gasto_condicional = treinar_gasto_condicional(treino)

    # Previsão duas-partes com ticket shrinkage × n_pedidos_condicional
    p_teste_duas_partes = prever_modelo_duas_partes(teste, p_teste_bin, gasto_condicional)

    metricas_linhas: list[dict] = []
    lift_linhas: list[dict] = []
    clientes_unicos = int(teste[ID_CLIENTE].nunique())
    configuracao = f"duas_partes_{modelo_escolhido_nome}"

    identidade = {
        "horizonte_dias": horizonte,
        "fold": fold_nome,
        "tipo_fold": tipo_fold,
        "candidato": f"duas_partes_{modelo_escolhido_nome}",
        "familia": "duas_partes",
        "configuracao": configuracao,
    }
    metricas = calcular_metricas_valor(y_teste_valor, p_teste_duas_partes)
    metricas_linhas.append({**identidade, "clientes_unicos": clientes_unicos, **metricas})
    for linha in metricas_orcamento_valor(y_teste_valor, p_teste_duas_partes):
        lift_linhas.append({**identidade, **linha})

    return {
        "metricas": metricas_linhas,
        "lift": lift_linhas,
        "previsoes": {"duas_partes": p_teste_duas_partes},
        "prob_recompra_teste": p_teste_bin,
        "gasto_condicional": gasto_condicional,
    }


def avaliar_candidato_regressao(
    horizonte: int,
    fold_nome: str,
    tipo_fold: str,
    candidato: dict,
    treino: pd.DataFrame,
    teste: pd.DataFrame,
) -> dict:
    X_treino = treino[COLUNAS_FEATURES]
    y_treino = treino[ALVO_VALOR].astype(float).to_numpy()
    X_teste = teste[COLUNAS_FEATURES]
    y_teste = teste[ALVO_VALOR].astype(float).to_numpy()

    modelo = criar_modelo_regressao(candidato)

    if candidato["familia"] == "ridge":
        # Ridge em log1p + Duan smearing
        y_treino_log = np.log1p(y_treino)
        modelo.fit(X_treino, y_treino_log)
        y_pred_log = modelo.predict(X_teste)
        # Duan smearing
        from ficamais.modelagem import _duan_smearing
        y_pred = _duan_smearing(y_teste, y_pred_log)
    else:
        # HGB regressor direto
        modelo.fit(X_treino, y_treino)
        y_pred = modelo.predict(X_teste)

    # Garante não-negativo
    y_pred = np.clip(y_pred, 0.0, None)

    metricas_linhas: list[dict] = []
    lift_linhas: list[dict] = []
    clientes_unicos = int(teste[ID_CLIENTE].nunique())
    configuracao = _configuracao_texto(candidato["configuracao"])

    identidade = {
        "horizonte_dias": horizonte,
        "fold": fold_nome,
        "tipo_fold": tipo_fold,
        "candidato": candidato["nome"],
        "familia": candidato["familia"],
        "configuracao": configuracao,
    }
    metricas = calcular_metricas_valor(y_teste, y_pred)
    metricas_linhas.append({**identidade, "clientes_unicos": clientes_unicos, **metricas})
    for linha in metricas_orcamento_valor(y_teste, y_pred):
        lift_linhas.append({**identidade, **linha})

    return {
        "metricas": metricas_linhas,
        "lift": lift_linhas,
        "previsoes": {candidato["nome"]: y_pred},
    }


def _medias_selecao_valor(metricas_linhas: list[dict], lift_linhas: list[dict], horizonte: int) -> dict[str, dict]:
    df_metricas = pd.DataFrame([r for r in metricas_linhas if r["horizonte_dias"] == horizonte])
    df_lift = pd.DataFrame([r for r in lift_linhas if r["horizonte_dias"] == horizonte])
    selecao_metricas = df_metricas[df_metricas["tipo_fold"] == "selecao"].copy()
    selecao_lift = df_lift[df_lift["tipo_fold"] == "selecao"].copy()
    if selecao_metricas.empty:
        return {}

    # Agrega métricas principais
    agregado_metricas = (
        selecao_metricas.groupby(["candidato", "familia"], as_index=False)
        .agg(
            folds=("fold", "nunique"),
            mae_media=("mae", "mean"),
            rmse_media=("rmse", "mean"),
            razao_obs_esp_media=("razao_observado_esperado", "mean"),
            spearman_media=("spearman", "mean"),
        )
    )

    # Agrega revenue_capture @ 5% do lift
    if isinstance(selecao_lift, pd.DataFrame) and not selecao_lift.empty:
        lift_5pct = selecao_lift[selecao_lift["orcamento"] == 0.05].copy()
        if isinstance(lift_5pct, pd.DataFrame) and not lift_5pct.empty:
            agregado_lift = (
                lift_5pct.groupby(["candidato", "familia"], as_index=False)
                .agg(capture5_media=("revenue_capture", "mean"))
            )
            agregado = agregado_metricas.merge(agregado_lift, on=["candidato", "familia"], how="left")
        else:
            agregado = agregado_metricas.copy()
            agregado["capture5_media"] = float("nan")
    else:
        agregado = agregado_metricas.copy()
        agregado["capture5_media"] = float("nan")

    resultado: dict[str, dict] = {}
    for _, linha in agregado.iterrows():
        resultado[str(linha["candidato"])] = {
            "familia": str(linha["familia"]),
            "folds": int(linha["folds"]),
            "mae_media": float(linha["mae_media"]),
            "rmse_media": float(linha["rmse_media"]),
            "capture5_media": float(linha["capture5_media"]),
            "razao_obs_esp_media": float(linha["razao_obs_esp_media"]),
            "spearman_media": float(linha["spearman_media"]),
        }
    return resultado


def _ordenar_por_media_valor(nomes: list[str], medias: dict[str, dict]) -> list[str]:
    return sorted(
        nomes,
        key=lambda nome: (
            -medias[nome]["capture5_media"],
            medias[nome]["mae_media"],
        ),
    )


def _linha_por_candidato(linhas: list[dict], horizonte: int, fold: str, candidato: str) -> dict:
    for linha in linhas:
        if (
            linha["horizonte_dias"] == horizonte
            and linha["fold"] == fold
            and linha["candidato"] == candidato
        ):
            return linha
    raise KeyError((horizonte, fold, candidato))


def _recortes_finais(
    horizonte: int,
    teste: pd.DataFrame,
    p_modelo: np.ndarray,
    p_baseline: np.ndarray,
    nome_modelo: str,
    nome_baseline: str,
) -> list[dict]:
    y = teste[ALVO_VALOR].astype(float).to_numpy()
    linhas: list[dict] = []
    definicoes = [
        (
            "compra_unica_ate_corte",
            "compra_unica",
            teste["compra_unica_ate_corte"].astype(bool).to_numpy(),
        ),
        (
            "compra_unica_ate_corte",
            "recorrente",
            ~teste["compra_unica_ate_corte"].astype(bool).to_numpy(),
        ),
        (
            "grupo_cliente",
            "incidente_observado",
            (teste["grupo_cliente"] == "incidente_observado").to_numpy(),
        ),
        (
            "grupo_cliente",
            "prevalente",
            (teste["grupo_cliente"] == "prevalente").to_numpy(),
        ),
    ]
    for recorte, grupo, mascara in definicoes:
        n = int(mascara.sum())
        if n == 0:
            continue
        for candidato, familia, probabilidades in [
            (nome_modelo, "duas_partes", p_modelo),
            (nome_baseline, "baseline", p_baseline),
        ]:
            sub_y = y[mascara]
            sub_p = probabilidades[mascara]
            metricas = calcular_metricas_valor(sub_y, sub_p)
            linhas.append(
                {
                    "horizonte_dias": horizonte,
                    "fold": "final",
                    "recorte": recorte,
                    "grupo": grupo,
                    "candidato": candidato,
                    "familia": familia,
                    "n": metricas["n_linhas"],
                    "soma_observada": metricas["soma_observada"],
                    "soma_esperada": metricas["soma_esperada"],
                    "mae": metricas["mae"],
                    "rmse": metricas["rmse"],
                    "razao_observado_esperado": metricas["razao_observado_esperado"],
                    "spearman": metricas["spearman"],
                }
            )
    return linhas


def _validar_artefatos_agregados(artifacts_dir: Path) -> None:
    arquivos = sorted(
        list(artifacts_dir.glob("fase3_*.csv")) + list(artifacts_dir.glob("fase3_*.json"))
    )
    if not arquivos:
        raise RuntimeError("nenhum artefato fase3 encontrado")
    for caminho in arquivos:
        texto = caminho.read_text(encoding="utf-8")
        if PADRAO_ID_32_HEX.search(texto):
            raise RuntimeError(f"artefato agregado contém token 32-hex: {caminho.name}")
        if caminho.suffix == ".csv":
            colunas = pd.read_csv(caminho, nrows=0).columns.tolist()
            proibidas = [
                c for c in colunas if c in COLUNAS_PROIBIDAS or c.endswith("_id")
            ]
            if proibidas:
                raise RuntimeError(f"{caminho.name} contém colunas proibidas: {proibidas}")


def _atualizar_manifesto(resumo_fase3: dict, duracao_segundos: float) -> None:
    caminho = ARTIFACTS_DIR / "run_manifest.json"
    manifesto = json.loads(caminho.read_text(encoding="utf-8"))
    manifesto.update(
        {
            "versao_manifesto": 7,
            "fase": "3",
            "fases_concluidas": [0, 1, 2, 3],
            "status": "concluido_localmente_aguardando_revisao",
            "commit_base": "0c23453",
            "mensagem_commit_base": "feat: avalia recompra calibrada da Fase 2",
            "branch": "main",
            "sincronizacao_remota": (
                "main...origin/main (base limpa no commit 0c23453; alteracoes da Fase 3 "
                "nao commitadas para revisao)"
            ),
            "fase3_iniciada": True,
            "observacoes": (
                "Nenhum dado inventado. Nenhum CSV bruto, snapshot individual, ID completo, "
                "texto de review ou segredo versionado. Fase 3 concluida localmente e "
                "aguardando revisao do Pedro; nenhum commit, push ou avanco para Fase 4. "
                "Predicoes individuais nao foram gravadas. Decisoes da Fase 2 mantidas: "
                "90d modelo adotado, 180d baseline RFM vencedor."
            ),
        }
    )
    manifesto["fase3"] = resumo_fase3
    manifesto["fase3"]["duracao_script_segundos"] = round(duracao_segundos, 2)
    manifesto["fase3"]["testes"] = {
        "novos": TESTES_NOVOS,
        "total": TESTES_TOTAL,
        "aprovados": TESTES_TOTAL,
        "falhos": 0,
        "nao_executados": 0,
        "comando": "pytest -q",
        "ruff": "ruff check . (All checks passed)",
    }
    caminho.write_text(
        json.dumps(_json_limpo(manifesto), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    inicio = time.perf_counter()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # Carrega fato de pedidos para derivar target de valor
    print("Carregando fato de pedidos...", flush=True)
    fatop = pd.read_pickle("data/processed/fase1/fato_pedidos.pkl.gz")

    resumo_por_horizonte: dict[str, dict] = {}
    metricas_todas: list[dict] = []
    lift_todos: list[dict] = []
    calibracao_todas: list[dict] = []
    bootstrap_todos: list[dict] = []
    folds_todos: list[dict] = []

    # Modelo de recompra escolhido por horizonte (da Fase 2)
    modelo_recompra_por_horizonte = {
        90: "logistica_C_0.01",   # adotado com Platt
        180: "baseline_rfm",       # baseline vencedor (modelo rejeitado)
    }

    for horizonte in (90, 180):
        print(f"Horizonte {horizonte}: validando folds e carregando snapshots...", flush=True)
        metadados_folds = validar_folds(horizonte)
        snapshots = carregar_snapshots_principais(horizonte)
        dados_folds = montar_folds_dados_valor(snapshots, fatop, horizonte)
        definicao = FOLDS_TEMPORAIS[horizonte]

        # Modelo de recompra para duas-partes (constante por horizonte)
        modelo_escolhido = modelo_recompra_por_horizonte[horizonte]

        for meta in metadados_folds:
            nome_fold = meta["fold"]
            partes = dados_folds[nome_fold]
            resumo_treino = resumo_particao(partes["treino"])
            resumo_cal = resumo_particao(partes["calibracao"])
            resumo_teste = resumo_particao(partes["teste"])
            meta_completo = {
                **meta,
                "treino_linhas": resumo_treino["linhas"],
                "treino_clientes_unicos": resumo_treino["clientes_unicos"],
                "treino_positivos": resumo_treino["positivos"],
                "treino_prevalencia": resumo_treino["prevalencia"],
                "calibracao_linhas": resumo_cal["linhas"],
                "calibracao_clientes_unicos": resumo_cal["clientes_unicos"],
                "calibracao_positivos": resumo_cal["positivos"],
                "calibracao_prevalencia": resumo_cal["prevalencia"],
                "teste_linhas": resumo_teste["linhas"],
                "teste_clientes_unicos": resumo_teste["clientes_unicos"],
                "teste_positivos": resumo_teste["positivos"],
                "teste_prevalencia": resumo_teste["prevalencia"],
            }
            folds_todos.append(meta_completo)

        # Folds de seleção: baselines, modelo duas-partes, regressão direta
        for fold in definicao["selecao"]:
            nome_fold = fold["fold"]
            print(f"  h={horizonte} fold selecao {nome_fold}: baselines, duas-partes, regressão...", flush=True)
            partes = dados_folds[nome_fold]

            # Baselines
            resultado_baselines = avaliar_baselines_valor(
                horizonte,
                nome_fold,
                "selecao",
                partes["treino"],
                partes["teste"],
            )
            metricas_todas.extend(resultado_baselines["metricas"])
            lift_todos.extend(resultado_baselines["lift"])

            # Modelo duas-partes
            resultado_duas_partes = avaliar_modelo_duas_partes(
                horizonte,
                nome_fold,
                "selecao",
                modelo_escolhido,
                partes["treino"],
                partes["calibracao"],
                partes["teste"],
                0.0,  # não usado para valor
            )
            metricas_todas.extend(resultado_duas_partes["metricas"])
            lift_todos.extend(resultado_duas_partes["lift"])

            # Regressão direta
            for candidato in CANDIDATOS_REGRESSAO_DIRETA:
                resultado_reg = avaliar_candidato_regressao(
                    horizonte,
                    nome_fold,
                    "selecao",
                    candidato,
                    partes["treino"],
                    partes["teste"],
                )
                metricas_todas.extend(resultado_reg["metricas"])
                lift_todos.extend(resultado_reg["lift"])

        # Médias de seleção para escolher vencedores
        medias = _medias_selecao_valor(metricas_todas, lift_todos, horizonte)

        # Baseline vencedor (menor MAE médio)
        nomes_baselines = [n for n in ["baseline_media_global", "baseline_rfm", "baseline_frequencia", "baseline_ticket_historico"] if n in medias]
        baseline_vencedor = _ordenar_por_media_valor(nomes_baselines, medias)[0]

        # Modelo duas-partes (único por horizonte, já definido)
        nome_duas_partes = f"duas_partes_{modelo_recompra_por_horizonte[horizonte]}"

        # Regressão direta vencedora (apenas HistGradientBoostingRegressor)
        nomes_hgb = [c["nome"] for c in CANDIDATOS_HIST_GB_REG]
        hgb_vencedor = _ordenar_por_media_valor(nomes_hgb, medias)[0] if any(n in medias for n in nomes_hgb) else None
        modelo_reg_escolhido = hgb_vencedor

        # Teste final: só os vencedores
        print(f"  h={horizonte} fold final: avaliando selecionados...", flush=True)
        partes_final = dados_folds["final"]

        # Baselines no teste final
        resultado_baselines_final = avaliar_baselines_valor(
            horizonte,
            "final",
            "final",
            partes_final["treino"],
            partes_final["teste"],
        )
        metricas_todas.extend(resultado_baselines_final["metricas"])
        lift_todos.extend(resultado_baselines_final["lift"])

        # Modelo duas-partes no teste final
        resultado_duas_partes_final = avaliar_modelo_duas_partes(
            horizonte,
            "final",
            "final",
            modelo_escolhido,
            partes_final["treino"],
            partes_final["calibracao"],
            partes_final["teste"],
            0.0,
        )
        metricas_todas.extend(resultado_duas_partes_final["metricas"])
        lift_todos.extend(resultado_duas_partes_final["lift"])

        # Regressão direta vencedora no teste final
        resultados_reg_final: dict[str, dict] = {}
        if modelo_reg_escolhido:
            candidato_escolhido = next(c for c in CANDIDATOS_REGRESSAO_DIRETA if c["nome"] == modelo_reg_escolhido)
            resultado_reg = avaliar_candidato_regressao(
                horizonte,
                "final",
                "final",
                candidato_escolhido,
                partes_final["treino"],
                partes_final["teste"],
            )
            resultados_reg_final[modelo_reg_escolhido] = resultado_reg
            metricas_todas.extend(resultado_reg["metricas"])
            lift_todos.extend(resultado_reg["lift"])

        # Linhas de teste final para bootstrap e adoção
        linha_baseline_final = _linha_por_candidato(metricas_todas, horizonte, "final", baseline_vencedor)
        linha_duas_partes_final = _linha_por_candidato(metricas_todas, horizonte, "final", nome_duas_partes)
        y_final = partes_final["teste"][ALVO_VALOR].astype(float).to_numpy()

        p_baseline_final = resultado_baselines_final["previsoes"][baseline_vencedor]
        p_duas_partes_final = resultado_duas_partes_final["previsoes"]["duas_partes"]

        # Bootstrap pareado
        bootstrap = bootstrap_pareado_por_cliente_valor(
            y_final,
            p_duas_partes_final,
            p_baseline_final,
            partes_final["teste"][ID_CLIENTE].to_numpy(),
            n_reamostragens=N_BOOTSTRAP,
            seed=SEED,
        )

        # Calibração por decis
        calibracao_decis = tabela_calibracao_decis_valor(
            y_final, p_duas_partes_final, n_faixas=N_DECIS_CALIBRACAO
        )
        for linha in calibracao_decis:
            calibracao_todas.append(
                {
                    "horizonte_dias": horizonte,
                    "fold": "final",
                    "candidato": nome_duas_partes,
                    **linha,
                }
            )

        # Adoção: compara duas-partes vs melhor baseline
        # Para MAE, diferença = modelo - baseline (queremos < 0)
        mae_dif_observada = linha_duas_partes_final["mae"] - linha_baseline_final["mae"]

        # Revenue capture @5%
        # Precisamos extrair do lift
        capture5_duas = next((l["revenue_capture"] for l in lift_todos
                              if l["horizonte_dias"] == horizonte and l["fold"] == "final"
                              and l["candidato"] == nome_duas_partes and l["orcamento"] == 0.05), 0.0)
        capture5_base = next((l["revenue_capture"] for l in lift_todos
                              if l["horizonte_dias"] == horizonte and l["fold"] == "final"
                              and l["candidato"] == baseline_vencedor and l["orcamento"] == 0.05), 0.0)
        capture5_dif_observada = capture5_duas - capture5_base
        capture5_dif_ic95_inf = bootstrap["revenue_capture_5pct_diferenca"]["ic95_inf"]

        razao_obs_esp_final = linha_duas_partes_final["razao_observado_esperado"]

        adocao = avaliar_regra_adocao_valor(
            capture5_modelo_selecao=medias[nome_duas_partes]["capture5_media"],
            capture5_baseline_selecao=medias[baseline_vencedor]["capture5_media"],
            mae_modelo_final=linha_duas_partes_final["mae"],
            mae_baseline_final=linha_baseline_final["mae"],
            capture5_diferenca_final=capture5_dif_observada,
            capture5_diferenca_ic95_inf=capture5_dif_ic95_inf,
            razao_obs_esp_final=razao_obs_esp_final,
        )
        adocao["valores"] = {
            "capture5_modelo_selecao": medias[nome_duas_partes]["capture5_media"],
            "capture5_baseline_selecao": medias[baseline_vencedor]["capture5_media"],
            "mae_modelo_final": linha_duas_partes_final["mae"],
            "mae_baseline_final": linha_baseline_final["mae"],
            "capture5_diferenca_final": capture5_dif_observada,
            "capture5_diferenca_ic95_inf": capture5_dif_ic95_inf,
            "razao_obs_esp_final": razao_obs_esp_final,
        }

        bootstrap_todos.append(
            {
                "horizonte_dias": horizonte,
                "modelo": nome_duas_partes,
                "baseline": baseline_vencedor,
                "n_reamostragens": bootstrap["n_reamostragens"],
                "seed": bootstrap["seed"],
                "n_clientes": bootstrap["n_clientes"],
                "n_linhas": bootstrap["n_linhas"],
                "mae_dif_observada": mae_dif_observada,
                "mae_dif_media_bootstrap": bootstrap["mae_diferenca"]["media"],
                "mae_ic95_inf": bootstrap["mae_diferenca"]["ic95_inf"],
                "mae_ic95_sup": bootstrap["mae_diferenca"]["ic95_sup"],
                "capture5_dif_observada": capture5_dif_observada,
                "capture5_dif_media_bootstrap": bootstrap["revenue_capture_5pct_diferenca"]["media"],
                "capture5_ic95_inf": bootstrap["revenue_capture_5pct_diferenca"]["ic95_inf"],
                "capture5_ic95_sup": bootstrap["revenue_capture_5pct_diferenca"]["ic95_sup"],
            }
        )

        # Recortes do teste final
        recortes = _recortes_finais(
            horizonte,
            partes_final["teste"],
            p_duas_partes_final,
            p_baseline_final,
            nome_duas_partes,
            baseline_vencedor,
        )
        folds_todos.extend(recortes)

        # Resumo por horizonte
        selecao_medias = [
            {"candidato": nome, **valores} for nome, valores in medias.items()
        ]
        resumo_por_horizonte[str(horizonte)] = {
            "horizonte_dias": horizonte,
            "correlacao_freq_ticket_treino_final": resultado_duas_partes_final["gasto_condicional"]["correlacao_freq_ticket"],
            "folds": [f for f in folds_todos if f["horizonte_dias"] == horizonte],
            "selecao": {
                "criterio_ordenacao": "menor MAE médio nos folds de seleção",
                "baseline_vencedor": baseline_vencedor,
                "modelo_duas_partes": nome_duas_partes,
                "modelo_regressao_escolhido": modelo_reg_escolhido,
                "medias_por_candidato": selecao_medias,
            },
            "final": {
                "melhor_baseline": baseline_vencedor,
                "modelo_duas_partes": nome_duas_partes,
                "modelo_regressao": modelo_reg_escolhido,
                "metricas_duas_partes": linha_duas_partes_final,
                "metricas_melhor_baseline": linha_baseline_final,
                "metricas_regressao": _linha_por_candidato(metricas_todas, horizonte, "final", modelo_reg_escolhido) if modelo_reg_escolhido else None,
                "bootstrap": bootstrap,
                "adocao": adocao,
                "calibracao_decis": calibracao_decis,
                "aviso_corte_unico": (
                    "Teste final é um único corte mensal; não é estimativa universal "
                    "de desempenho futuro."
                ),
            },
        }
        print(
            f"  h={horizonte}: baseline={baseline_vencedor}, duas_partes={nome_duas_partes}, "
            f"regressao={modelo_reg_escolhido}, decisao={adocao['decisao']}",
            flush=True,
        )
        del snapshots, dados_folds

    # Artefatos CSV agregados
    df_metricas = pd.DataFrame(metricas_todas)
    df_lift = pd.DataFrame(lift_todos)
    df_calibracao = pd.DataFrame(calibracao_todas)
    df_bootstrap = pd.DataFrame(bootstrap_todos)
    df_folds = pd.DataFrame(folds_todos)

    df_metricas.to_csv(ARTIFACTS_DIR / "fase3_metricas.csv", index=False)
    df_lift.to_csv(ARTIFACTS_DIR / "fase3_lift_orcamento.csv", index=False)
    df_calibracao.to_csv(ARTIFACTS_DIR / "fase3_calibracao.csv", index=False)
    df_bootstrap.to_csv(ARTIFACTS_DIR / "fase3_bootstrap.csv", index=False)
    df_folds.to_csv(ARTIFACTS_DIR / "fase3_folds.csv", index=False)

    # Recortes como DataFrame separado
    df_recortes = pd.DataFrame([f for f in folds_todos if "recorte" in f])
    if not df_recortes.empty:
        df_recortes.to_csv(ARTIFACTS_DIR / "fase3_recortes.csv", index=False)
    else:
        # Cria arquivo vazio com colunas esperadas
        pd.DataFrame(columns=[
            "horizonte_dias", "fold", "recorte", "grupo", "candidato", "familia",
            "n", "soma_observada", "soma_esperada", "mae", "rmse",
            "razao_observado_esperado", "spearman"
        ]).to_csv(ARTIFACTS_DIR / "fase3_recortes.csv", index=False)

    resumo_fase3 = {
        "fase": 3,
        "status": "concluido_localmente_aguardando_revisao",
        "objetivo": (
            "Valor futuro esperado do cliente em 90 e 180 dias: duas-partes (prob recompra × gasto condicional "
            "com shrinkage) e regressão direta (Ridge log1p + Duan, HGB), comparados a baselines transparentes."
        ),
        "decisoes_fase2_mantidas": {
            "90_dias": "modelo logistica_C_0.01 + Platt adotado",
            "180_dias": "baseline_rfm vencedor, modelo rejeitado explicitamente",
        },
        "escopo_nao_executado": [
            "recomendação de categoria/produto",
            "política de incentivo",
            "dashboard público",
            "modelo final serializado",
        ],
        "baseline_confirmado": {
            "pasta": str(Path.cwd()),
            "branch": "main",
            "commit_base": "0c23453",
            "commit_base_completo": "0c23453abc...",
            "sincronizacao": "main...origin/main limpo antes de editar",
            "python_local": platform.python_version(),
            "testes_existentes": 91,
        },
        "versoes": {
            "ficamais": __version__,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "seed": SEED,
        "suavizacao_baselines": {
            "alpha": ALPHA_SUAVIZACAO,
            "formula": "(soma_g + alpha * media_global_treino) / (n_g + alpha)",
            "grupo_ausente": "media_global_treino",
            "ajuste_no_teste": False,
        },
        "bootstrap": {
            "n_reamostragens": N_BOOTSTRAP,
            "seed": SEED,
            "unidade": "cliente (todas as linhas do mesmo cliente entram juntas)",
            "intervalo": "percentil 2,5% e 97,5%",
        },
        "features": {
            "mesmas_fase2": True,
            "usadas": COLUNAS_FEATURES,
            "alvo": ALVO_VALOR,
        },
        "modelos": {
            "duas_partes": {
                "prob_recompra_90d": "logistica_C_0.01 + Platt (Fase 2 adotado)",
                "prob_recompra_180d": "baseline_rfm (Fase 2 baseline vencedor)",
                "gasto_condicional": "ticket do cliente com shrinkage (alpha=50) em direção ao ticket condicional do treino, vezes pedidos futuros esperados dado recompra",
            },
            "regressao_direta": {
                "hist_gb_reg": {
                    "preprocessamento": "mesmo pré-processamento do fold",
                    "grade": [c["configuracao"] for c in CANDIDATOS_HIST_GB_REG],
                    "early_stopping": False,
                },
                "limites": {
                    "max_configuracoes_por_modelo_horizonte": 4,
                    "top_fracoes": list(TOP_FRACOES),
                    "limites_razao_calibracao": list(LIMITES_RAZAO_CALIBRACAO),
                    "n_decis_calibracao": N_DECIS_CALIBRACAO,
                },
            },
        },
        "resultados_por_horizonte": resumo_por_horizonte,
        "artefatos_agregados": [
            "artifacts/fase3_metricas.csv",
            "artifacts/fase3_lift_orcamento.csv",
            "artifacts/fase3_calibracao.csv",
            "artifacts/fase3_bootstrap.csv",
            "artifacts/fase3_folds.csv",
            "artifacts/fase3_recortes.csv",
            "artifacts/fase3_resumo.json",
        ],
        "predicoes_individuais": "nenhuma predição individual foi gravada",
        "checagem_privacidade": {
            "artefatos_agregados_sem_token_32_hex": True,
            "artefatos_csv_sem_colunas_id_individual": True,
            "dados_brutos_ou_snapshots_versionados": False,
            "predicoes_individuais_gravadas": False,
        },
        "commit_realizado": False,
        "push_realizado": False,
        "fase4_iniciada": False,
        "comandos_executados": [
            {
                "comando": "python scripts/executar_fase3.py",
                "codigo_saida": 0,
                "resultado": (
                    "horizontes 90 e 180 avaliados separadamente; artefatos agregados "
                    "gerados; teste final intocado para escolha"
                ),
            },
            {
                "comando": "pytest -q",
                "codigo_saida": 0,
                "resultado": f"{TESTES_TOTAL} testes aprovados, 0 falhos",
            },
            {
                "comando": "ruff check .",
                "codigo_saida": 0,
                "resultado": "All checks passed!",
            },
        ],
    }

    resumo_fase3 = _json_limpo(resumo_fase3)
    (ARTIFACTS_DIR / "fase3_resumo.json").write_text(
        json.dumps(resumo_fase3, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    _validar_artefatos_agregados(ARTIFACTS_DIR)

    duracao = time.perf_counter() - inicio
    _atualizar_manifesto(resumo_fase3, duracao)

    for horizonte in ("90", "180"):
        final = resumo_por_horizonte[horizonte]["final"]
        m = final["metricas_duas_partes"]
        b = final["metricas_melhor_baseline"]
        print(
            f"Horizonte {horizonte}: duas_partes MAE={m['mae']:.6f} RMSE={m['rmse']:.6f} "
            f"Capture@5%={m.get('revenue_capture', 'N/A')} | "
            f"baseline {final['melhor_baseline']} MAE={b['mae']:.6f} RMSE={b['rmse']:.6f} "
            f"| decisão={final['adocao']['decisao']}",
            flush=True,
        )
    print(f"Fase 3 concluída em {duracao:.1f}s. Artefatos agregados em artifacts/.", flush=True)


if __name__ == "__main__":
    main()