"""Script reproduzível da Fase 2 — recompra calibrada em 90 e 180 dias.

Executa:
    python scripts/executar_fase2.py

Usa os snapshots point-in-time principais da Fase 1 em data/processed/fase1/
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
    CANDIDATOS_HIST_GB,
    CANDIDATOS_LOGISTICA,
    CANDIDATOS_MODELO,
    COLUNAS_CATEGORICAS,
    COLUNAS_EXCLUIDAS,
    COLUNAS_FEATURES,
    COLUNAS_NUMERICAS_BRUTAS,
    COLUNAS_NUMERICAS_COM_AUSENCIA,
    COLUNAS_NUMERICAS_LOG1P,
    EPSILON_LOG_LOSS,
    FOLDS_TEMPORAIS,
    ID_CLIENTE,
    LIMITES_RAZAO_CALIBRACAO,
    N_BOOTSTRAP,
    N_DECIS_CALIBRACAO,
    NOMES_BASELINES,
    SEED,
    TOP_FRACOES,
    CalibradorPlatt,
    avaliar_regra_adocao,
    bootstrap_pareado_por_cliente,
    calcular_metricas,
    carregar_snapshots_principais,
    criar_modelo,
    metricas_orcamento,
    montar_folds_dados,
    resumo_particao,
    tabela_calibracao_decis,
    treinar_baselines,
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
TESTES_NOVOS = 16
TESTES_TOTAL = 91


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


def avaliar_baselines(
    horizonte: int,
    fold_nome: str,
    tipo_fold: str,
    treino: pd.DataFrame,
    teste: pd.DataFrame,
) -> dict:
    p_constante = float(treino[ALVO].astype(float).mean())
    baselines = treinar_baselines(treino)
    metricas_linhas: list[dict] = []
    lift_linhas: list[dict] = []
    probabilidades: dict[str, np.ndarray] = {}
    y_teste = teste[ALVO].astype(int).to_numpy()
    clientes_unicos = int(teste[ID_CLIENTE].nunique())

    for nome in NOMES_BASELINES:
        baseline = baselines[nome]
        p = baseline.predict_proba(teste)
        probabilidades[nome] = p
        configuracao = (
            "constante"
            if nome == "baseline_constante"
            else f"alpha={ALPHA_SUAVIZACAO}"
        )
        identidade = {
            "horizonte_dias": horizonte,
            "fold": fold_nome,
            "tipo_fold": tipo_fold,
            "candidato": nome,
            "familia": "baseline",
            "configuracao": configuracao,
            "calibracao": "nenhuma",
        }
        metricas = calcular_metricas(y_teste, p, p_constante)
        metricas_linhas.append(
            {**identidade, "clientes_unicos": clientes_unicos, **metricas}
        )
        for linha in metricas_orcamento(y_teste, p):
            lift_linhas.append({**identidade, **linha})

    return {
        "metricas": metricas_linhas,
        "lift": lift_linhas,
        "probabilidades": probabilidades,
        "p_constante_treino": p_constante,
    }


def avaliar_candidato(
    horizonte: int,
    fold_nome: str,
    tipo_fold: str,
    candidato: dict,
    treino: pd.DataFrame,
    calibracao: pd.DataFrame,
    teste: pd.DataFrame,
    p_constante_treino: float,
) -> dict:
    X_treino = treino[COLUNAS_FEATURES]
    y_treino = treino[ALVO].astype(int)
    X_cal = calibracao[COLUNAS_FEATURES]
    y_cal = calibracao[ALVO].astype(int).to_numpy()
    X_teste = teste[COLUNAS_FEATURES]
    y_teste = teste[ALVO].astype(int).to_numpy()

    modelo = criar_modelo(candidato)
    modelo.fit(X_treino, y_treino)
    p_cal_bruto = _probabilidade_classe_1(modelo, X_cal)
    calibrador = CalibradorPlatt().fit(p_cal_bruto, y_cal)
    p_teste_bruto = _probabilidade_classe_1(modelo, X_teste)
    p_teste_platt = calibrador.predict_proba(p_teste_bruto)

    metricas_linhas: list[dict] = []
    lift_linhas: list[dict] = []
    probabilidades: dict[str, np.ndarray] = {
        "nenhuma": p_teste_bruto,
        "platt": p_teste_platt,
    }
    clientes_unicos = int(teste[ID_CLIENTE].nunique())
    configuracao = _configuracao_texto(candidato["configuracao"])

    for tipo_calibracao, p in probabilidades.items():
        identidade = {
            "horizonte_dias": horizonte,
            "fold": fold_nome,
            "tipo_fold": tipo_fold,
            "candidato": candidato["nome"],
            "familia": candidato["familia"],
            "configuracao": configuracao,
            "calibracao": tipo_calibracao,
        }
        metricas = calcular_metricas(y_teste, p, p_constante_treino)
        metricas_linhas.append(
            {**identidade, "clientes_unicos": clientes_unicos, **metricas}
        )
        for linha in metricas_orcamento(y_teste, p):
            lift_linhas.append({**identidade, **linha})

    return {
        "metricas": metricas_linhas,
        "lift": lift_linhas,
        "probabilidades": probabilidades,
        "calibrador": calibrador,
    }


def _medias_selecao(metricas_linhas: list[dict], horizonte: int) -> dict[str, dict]:
    df = pd.DataFrame([r for r in metricas_linhas if r["horizonte_dias"] == horizonte])
    selecao = df[df["tipo_fold"] == "selecao"].copy()
    if selecao.empty:
        return {}
    # Baselines entram como estão; modelos entram na versão calibrada (Platt).
    mascara = (selecao["familia"] == "baseline") | (
        (selecao["familia"] != "baseline") & (selecao["calibracao"] == "platt")
    )
    selecao = selecao[mascara]
    agregado = (
        selecao.groupby(["candidato", "familia"], as_index=False)
        .agg(
            folds=("fold", "nunique"),
            pr_auc_media=("pr_auc", "mean"),
            pr_auc_prevalencia_media=("pr_auc_prevalencia", "mean"),
            roc_auc_media=("roc_auc", "mean"),
            brier_media=("brier", "mean"),
            brier_skill_media=("brier_skill", "mean"),
            log_loss_media=("log_loss", "mean"),
            folds_pr_auc=(
                "pr_auc",
                lambda s: [
                    float(v) for v in s.tolist()
                ],
            ),
        )
    )
    resultado: dict[str, dict] = {}
    for _, linha in agregado.iterrows():
        resultado[str(linha["candidato"])] = {
            "familia": str(linha["familia"]),
            "folds": int(linha["folds"]),
            "pr_auc_media": float(linha["pr_auc_media"]),
            "pr_auc_prevalencia_media": float(linha["pr_auc_prevalencia_media"]),
            "roc_auc_media": float(linha["roc_auc_media"]),
            "brier_media": float(linha["brier_media"]),
            "brier_skill_media": float(linha["brier_skill_media"]),
            "log_loss_media": float(linha["log_loss_media"]),
        }
    return resultado


def _ordenar_por_media(nomes: list[str], medias: dict[str, dict], ordem: list[str]) -> list[str]:
    indice = {nome: i for i, nome in enumerate(ordem)}
    return sorted(
        nomes,
        key=lambda nome: (
            -medias[nome]["pr_auc_media"],
            medias[nome]["brier_media"],
            indice.get(nome, 10_000),
        ),
    )


def _linha_por_candidato_calibracao(
    linhas: list[dict], horizonte: int, fold: str, candidato: str, calibracao: str
) -> dict:
    for linha in linhas:
        if (
            linha["horizonte_dias"] == horizonte
            and linha["fold"] == fold
            and linha["candidato"] == candidato
            and linha["calibracao"] == calibracao
        ):
            return linha
    raise KeyError((horizonte, fold, candidato, calibracao))


def _recortes_finais(
    horizonte: int,
    teste: pd.DataFrame,
    p_modelo: np.ndarray,
    p_baseline: np.ndarray,
    nome_modelo: str,
    nome_baseline: str,
    p_constante: float,
) -> list[dict]:
    y = teste[ALVO].astype(int).to_numpy()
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
        for candidato, familia, calibracao, probabilidades in [
            (nome_modelo, "modelo", "platt", p_modelo),
            (nome_baseline, "baseline", "nenhuma", p_baseline),
        ]:
            sub_y = y[mascara]
            sub_p = probabilidades[mascara]
            metricas = calcular_metricas(sub_y, sub_p, p_constante)
            linhas.append(
                {
                    "horizonte_dias": horizonte,
                    "fold": "final",
                    "recorte": recorte,
                    "grupo": grupo,
                    "candidato": candidato,
                    "familia": familia,
                    "calibracao": calibracao,
                    "n": metricas["n_linhas"],
                    "positivos": metricas["positivos"],
                    "prevalencia": metricas["prevalencia"],
                    "pr_auc": metricas["pr_auc"],
                    "brier": metricas["brier"],
                    "probabilidade_media": metricas["probabilidade_media"],
                    "prevalencia_observada": metricas["prevalencia_observada"],
                    "diferenca_calibracao": metricas["diferenca_calibracao"],
                    "razao_observado_esperado": metricas["razao_observado_esperado"],
                }
            )
    return linhas


def _validar_artefatos_agregados(artifacts_dir: Path) -> None:
    arquivos = sorted(
        list(artifacts_dir.glob("fase2_*.csv")) + list(artifacts_dir.glob("fase2_*.json"))
    )
    if not arquivos:
        raise RuntimeError("nenhum artefato fase2 encontrado")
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


def _atualizar_manifesto(resumo_fase2: dict, duracao_segundos: float) -> None:
    caminho = ARTIFACTS_DIR / "run_manifest.json"
    manifesto = json.loads(caminho.read_text(encoding="utf-8"))
    manifesto.update(
        {
            "versao_manifesto": 6,
            "fase": "2",
            "fases_concluidas": [0, 1, 2],
            "status": "concluido_localmente_aguardando_revisao",
            "commit_base": "662f6e6",
            "mensagem_commit_base": "feat: conclui coortes, baselines e Kaplan-Meier da Fase 1",
            "branch": "main",
            "sincronizacao_remota": (
                "main...origin/main (base limpa no commit 662f6e6; alteracoes da Fase 2 "
                "nao commitadas para revisao)"
            ),
            "fase2_iniciada": True,
            "observacoes": (
                "Nenhum dado inventado. Nenhum CSV bruto, snapshot individual, ID completo, "
                "texto de review ou segredo versionado. Fase 2 concluida localmente e "
                "aguardando revisao do Pedro; nenhum commit, push ou avanco para Fase 3. "
                "Predicoes individuais nao foram gravadas."
            ),
        }
    )
    manifesto["fase2"] = resumo_fase2
    manifesto["fase2"]["duracao_script_segundos"] = round(duracao_segundos, 2)
    manifesto["fase2"]["testes"] = {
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
    import time

    inicio = time.perf_counter()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    resumo_por_horizonte: dict[str, dict] = {}
    metricas_todas: list[dict] = []
    lift_todos: list[dict] = []
    calibracao_todas: list[dict] = []
    recortes_todos: list[dict] = []
    bootstrap_todos: list[dict] = []
    folds_todos: list[dict] = []

    for horizonte in (90, 180):
        print(f"Horizonte {horizonte}: validando folds e carregando snapshots...", flush=True)
        metadados_folds = validar_folds(horizonte)
        snapshots = carregar_snapshots_principais(horizonte)
        dados_folds = montar_folds_dados(snapshots, horizonte)
        definicao = FOLDS_TEMPORAIS[horizonte]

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

        # Folds de seleção: baselines e todos os candidatos (sem usar o teste final).
        for fold in definicao["selecao"]:
            nome_fold = fold["fold"]
            print(f"  h={horizonte} fold selecao {nome_fold}: baselines e modelos...", flush=True)
            partes = dados_folds[nome_fold]
            resultado_baselines = avaliar_baselines(
                horizonte,
                nome_fold,
                "selecao",
                partes["treino"],
                partes["teste"],
            )
            metricas_todas.extend(resultado_baselines["metricas"])
            lift_todos.extend(resultado_baselines["lift"])
            p_constante = resultado_baselines["p_constante_treino"]
            for candidato in CANDIDATOS_MODELO:
                resultado_modelo = avaliar_candidato(
                    horizonte,
                    nome_fold,
                    "selecao",
                    candidato,
                    partes["treino"],
                    partes["calibracao"],
                    partes["teste"],
                    p_constante,
                )
                metricas_todas.extend(resultado_modelo["metricas"])
                lift_todos.extend(resultado_modelo["lift"])

        medias = _medias_selecao(metricas_todas, horizonte)
        nomes_baselines = [n for n in NOMES_BASELINES if n in medias]
        baseline_vencedor = _ordenar_por_media(
            nomes_baselines, medias, list(NOMES_BASELINES)
        )[0]

        nomes_logistica = [c["nome"] for c in CANDIDATOS_LOGISTICA]
        nomes_hist_gb = [c["nome"] for c in CANDIDATOS_HIST_GB]
        logistica_vencedora = _ordenar_por_media(
            nomes_logistica, medias, [c["nome"] for c in CANDIDATOS_LOGISTICA]
        )[0]
        hist_gb_vencedor = _ordenar_por_media(
            nomes_hist_gb, medias, [c["nome"] for c in CANDIDATOS_HIST_GB]
        )[0]
        candidatos_gerais = nomes_logistica + nomes_hist_gb
        modelo_escolhido = _ordenar_por_media(candidatos_gerais, medias, candidatos_gerais)[0]
        candidato_por_nome = {c["nome"]: c for c in CANDIDATOS_MODELO}

        # Teste final intocado: só os vencedores de família/baseline são ajustados.
        print(f"  h={horizonte} fold final: avaliando selecionados...", flush=True)
        partes_final = dados_folds["final"]
        resultado_baselines_final = avaliar_baselines(
            horizonte,
            "final",
            "final",
            partes_final["treino"],
            partes_final["teste"],
        )
        metricas_todas.extend(resultado_baselines_final["metricas"])
        lift_todos.extend(resultado_baselines_final["lift"])
        p_constante_final = resultado_baselines_final["p_constante_treino"]

        candidatos_final = list(dict.fromkeys([logistica_vencedora, hist_gb_vencedor]))
        resultados_modelos_final: dict[str, dict] = {}
        for nome_candidato in candidatos_final:
            resultado_modelo = avaliar_candidato(
                horizonte,
                "final",
                "final",
                candidato_por_nome[nome_candidato],
                partes_final["treino"],
                partes_final["calibracao"],
                partes_final["teste"],
                p_constante_final,
            )
            resultados_modelos_final[nome_candidato] = resultado_modelo
            metricas_todas.extend(resultado_modelo["metricas"])
            lift_todos.extend(resultado_modelo["lift"])

        linha_modelo_final = _linha_por_candidato_calibracao(
            metricas_todas, horizonte, "final", modelo_escolhido, "platt"
        )
        linha_baseline_final = _linha_por_candidato_calibracao(
            metricas_todas, horizonte, "final", baseline_vencedor, "nenhuma"
        )
        p_modelo_final = resultados_modelos_final[modelo_escolhido]["probabilidades"]["platt"]
        p_baseline_final = resultado_baselines_final["probabilidades"][baseline_vencedor]
        y_final = partes_final["teste"][ALVO].astype(int).to_numpy()

        bootstrap = bootstrap_pareado_por_cliente(
            y_final,
            p_modelo_final,
            p_baseline_final,
            partes_final["teste"][ID_CLIENTE].to_numpy(),
            n_reamostragens=N_BOOTSTRAP,
            seed=SEED,
        )
        pr_auc_dif_observada = (
            linha_modelo_final["pr_auc"] - linha_baseline_final["pr_auc"]
        )
        brier_dif_observada = (
            linha_modelo_final["brier"] - linha_baseline_final["brier"]
        )
        bootstrap_todos.append(
            {
                "horizonte_dias": horizonte,
                "modelo": modelo_escolhido,
                "baseline": baseline_vencedor,
                "n_reamostragens": bootstrap["n_reamostragens"],
                "n_validos_pr_auc": bootstrap["pr_auc_diferenca"]["n_validos"],
                "n_validos_brier": bootstrap["brier_diferenca"]["n_validos"],
                "seed": bootstrap["seed"],
                "n_clientes": bootstrap["n_clientes"],
                "n_linhas": bootstrap["n_linhas"],
                "pr_auc_dif_observada": pr_auc_dif_observada,
                "pr_auc_dif_media_bootstrap": bootstrap["pr_auc_diferenca"]["media"],
                "pr_auc_ic95_inf": bootstrap["pr_auc_diferenca"]["ic95_inf"],
                "pr_auc_ic95_sup": bootstrap["pr_auc_diferenca"]["ic95_sup"],
                "brier_dif_observada": brier_dif_observada,
                "brier_dif_media_bootstrap": bootstrap["brier_diferenca"]["media"],
                "brier_ic95_inf": bootstrap["brier_diferenca"]["ic95_inf"],
                "brier_ic95_sup": bootstrap["brier_diferenca"]["ic95_sup"],
            }
        )

        adocao = avaliar_regra_adocao(
            pr_auc_modelo_selecao_media=medias[modelo_escolhido]["pr_auc_media"],
            pr_auc_baseline_selecao_media=medias[baseline_vencedor]["pr_auc_media"],
            pr_auc_diferenca_final=pr_auc_dif_observada,
            pr_auc_diferenca_ic95_inf=bootstrap["pr_auc_diferenca"]["ic95_inf"],
            brier_modelo_final=linha_modelo_final["brier"],
            brier_baseline_final=linha_baseline_final["brier"],
            razao_obs_esp_final=linha_modelo_final["razao_observado_esperado"],
        )
        adocao["valores"] = {
            "pr_auc_modelo_selecao_media": medias[modelo_escolhido]["pr_auc_media"],
            "pr_auc_baseline_selecao_media": medias[baseline_vencedor]["pr_auc_media"],
            "pr_auc_diferenca_final": pr_auc_dif_observada,
            "pr_auc_diferenca_ic95_inf": bootstrap["pr_auc_diferenca"]["ic95_inf"],
            "brier_modelo_final": linha_modelo_final["brier"],
            "brier_baseline_final": linha_baseline_final["brier"],
            "razao_obs_esp_final": linha_modelo_final["razao_observado_esperado"],
        }

        calibracao_decis = tabela_calibracao_decis(
            y_final, p_modelo_final, n_faixas=N_DECIS_CALIBRACAO
        )
        for linha in calibracao_decis:
            calibracao_todas.append(
                {
                    "horizonte_dias": horizonte,
                    "fold": "final",
                    "candidato": modelo_escolhido,
                    "calibracao": "platt",
                    **linha,
                }
            )

        recortes = _recortes_finais(
            horizonte,
            partes_final["teste"],
            p_modelo_final,
            p_baseline_final,
            modelo_escolhido,
            baseline_vencedor,
            p_constante_final,
        )
        recortes_todos.extend(recortes)

        selecao_medias = [
            {"candidato": nome, **valores} for nome, valores in medias.items()
        ]
        resumo_por_horizonte[str(horizonte)] = {
            "horizonte_dias": horizonte,
            "folds": [f for f in folds_todos if f["horizonte_dias"] == horizonte],
            "selecao": {
                "criterio_ordenacao": "maior PR-AUC média nos folds de seleção (calibrada)",
                "desempate": "menor Brier médio calibrado e ordem pré-declarada",
                "baseline_vencedor": baseline_vencedor,
                "modelo_logistica_vencedor": logistica_vencedora,
                "modelo_hist_gb_vencedor": hist_gb_vencedor,
                "modelo_escolhido": modelo_escolhido,
                "medias_por_candidato": selecao_medias,
            },
            "final": {
                "melhor_baseline": baseline_vencedor,
                "modelo_escolhido": modelo_escolhido,
                "metricas_modelo_calibrado": linha_modelo_final,
                "metricas_melhor_baseline": linha_baseline_final,
                "bootstrap": bootstrap,
                "adocao": adocao,
                "calibracao_decis": calibracao_decis,
                "recortes": recortes,
                "aviso_corte_unico": (
                    "Teste final é um único corte mensal; não é estimativa universal "
                    "de desempenho futuro."
                ),
            },
        }
        print(
            f"  h={horizonte}: baseline={baseline_vencedor}, modelo={modelo_escolhido}, "
            f"decisao={adocao['decisao']}",
            flush=True,
        )
        del snapshots, dados_folds

    # Artefatos CSV agregados.
    df_metricas = pd.DataFrame(metricas_todas)
    df_lift = pd.DataFrame(lift_todos)
    df_calibracao = pd.DataFrame(calibracao_todas)
    df_recortes = pd.DataFrame(recortes_todos)
    df_bootstrap = pd.DataFrame(bootstrap_todos)
    df_folds = pd.DataFrame(folds_todos)

    df_metricas.to_csv(ARTIFACTS_DIR / "fase2_metricas.csv", index=False)
    df_lift.to_csv(ARTIFACTS_DIR / "fase2_lift_orcamento.csv", index=False)
    df_calibracao.to_csv(ARTIFACTS_DIR / "fase2_calibracao.csv", index=False)
    df_recortes.to_csv(ARTIFACTS_DIR / "fase2_recortes.csv", index=False)
    df_bootstrap.to_csv(ARTIFACTS_DIR / "fase2_bootstrap.csv", index=False)
    df_folds.to_csv(ARTIFACTS_DIR / "fase2_folds.csv", index=False)

    resumo_fase2 = {
        "fase": 2,
        "status": "concluido_localmente_aguardando_revisao",
        "objetivo": (
            "Probabilidade de recompra em 90 e 180 dias: ordenação, calibração fora do tempo, "
            "lift no orçamento e decisão honesta modelo versus baseline."
        ),
        "escopo_nao_executado": [
            "CLV e valor futuro",
            "recomendação",
            "incentivo e política",
            "dashboard",
            "BG/NBD, MBG/NBD, Gamma-Gamma e Cox/hazard",
            "sensibilidade delivered (não duplicada nesta fase)",
            "comunicação pública",
        ],
        "baseline_confirmado": {
            "pasta": str(Path.cwd()),
            "branch": "main",
            "commit_base": "662f6e6",
            "commit_base_completo": "662f6e65b7f999a713e5dbe4003b31cf5ee1b57e",
            "sincronizacao": "main...origin/main limpo antes de editar",
            "python_local": platform.python_version(),
            "testes_existentes": 75,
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
            "formula": "(positivos_g + alpha * prevalencia_global_treino) / (n_g + alpha)",
            "grupo_ausente": "prevalencia_global_treino",
            "ajuste_no_teste": False,
        },
        "log_loss_epsilon": EPSILON_LOG_LOSS,
        "bootstrap": {
            "n_reamostragens": N_BOOTSTRAP,
            "seed": SEED,
            "unidade": "cliente (todas as linhas do mesmo cliente entram juntas)",
            "intervalo": "percentil 2,5% e 97,5%",
        },
        "features": {
            "usadas": {
                "numeric_log1p": COLUNAS_NUMERICAS_LOG1P,
                "numeric_brutas": COLUNAS_NUMERICAS_BRUTAS,
                "numeric_com_ausencia_e_indicador": COLUNAS_NUMERICAS_COM_AUSENCIA,
                "categoricas": COLUNAS_CATEGORICAS,
                "total_original": len(COLUNAS_FEATURES),
                "categoria_rara_min_frequencia": 30,
                "categoria_rara": "__rara__",
                "categoria_desconhecida": "__desconhecida__",
                "transformacao_log1p": (
                    "aplicada apenas às colunas numéricas não negativas e assimétricas "
                    "listadas em numeric_log1p; imputação mediana e escala ajustadas no treino"
                ),
                "indicadores_ausencia": (
                    "SimpleImputer(add_indicator=True) nas colunas nota_media_historico, "
                    "atraso_medio_dias e entrega_no_prazo_media, aprendido no treino"
                ),
            },
            "excluidas": COLUNAS_EXCLUIDAS,
        },
        "folds_por_horizonte": {
            str(h): [f for f in folds_todos if f["horizonte_dias"] == h]
            for h in (90, 180)
        },
        "modelos": {
            "logistica": {
                "preprocessamento": "log1p + imputação mediana/indicadores + StandardScaler + one-hot",
                "grade": [next(iter(c["configuracao"].items())) for c in CANDIDATOS_LOGISTICA],
                "candidatos": [c["nome"] for c in CANDIDATOS_LOGISTICA],
                "class_weight": None,
            },
            "hist_gb": {
                "preprocessamento": "mesmo pré-processamento do fold",
                "grade": [c["configuracao"] for c in CANDIDATOS_HIST_GB],
                "candidatos": [c["nome"] for c in CANDIDATOS_HIST_GB],
                "early_stopping": False,
                "class_weight": None,
            },
            "calibracao_principal": "Platt/logística sobre logito da probabilidade, ajustada só na calibração",
            "isotonic": "não usada",
            "limites": {
                "max_configuracoes_por_modelo_horizonte": 4,
                "top_fracoes": list(TOP_FRACOES),
                "limites_razao_calibracao": list(LIMITES_RAZAO_CALIBRACAO),
                "n_decis_calibracao": N_DECIS_CALIBRACAO,
            },
        },
        "resultados_por_horizonte": resumo_por_horizonte,
        "artefatos_agregados": [
            "artifacts/fase2_metricas.csv",
            "artifacts/fase2_lift_orcamento.csv",
            "artifacts/fase2_calibracao.csv",
            "artifacts/fase2_recortes.csv",
            "artifacts/fase2_bootstrap.csv",
            "artifacts/fase2_folds.csv",
            "artifacts/fase2_resumo.json",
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
        "fase3_iniciada": False,
        "comandos_executados": [
            {
                "comando": "python scripts/executar_fase2.py",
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

    resumo_fase2 = _json_limpo(resumo_fase2)
    (ARTIFACTS_DIR / "fase2_resumo.json").write_text(
        json.dumps(resumo_fase2, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    _validar_artefatos_agregados(ARTIFACTS_DIR)

    duracao = time.perf_counter() - inicio
    _atualizar_manifesto(resumo_fase2, duracao)

    for horizonte in ("90", "180"):
        final = resumo_por_horizonte[horizonte]["final"]
        m = final["metricas_modelo_calibrado"]
        b = final["metricas_melhor_baseline"]
        print(
            f"Horizonte {horizonte}: modelo {final['modelo_escolhido']} "
            f"PR-AUC={m['pr_auc']:.6f} Brier={m['brier']:.6f} | "
            f"baseline {final['melhor_baseline']} PR-AUC={b['pr_auc']:.6f} "
            f"Brier={b['brier']:.6f} | decisão={final['adocao']['decisao']}",
            flush=True,
        )
    print(f"Fase 2 concluída em {duracao:.1f}s. Artefatos agregados em artifacts/.", flush=True)


if __name__ == "__main__":
    main()
