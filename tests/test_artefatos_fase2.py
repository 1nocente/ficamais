"""Testes de privacidade e consistência dos artefatos agregados da Fase 2."""

import json
import re
from pathlib import Path

import pandas as pd

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"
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


def _arquivos_fase2():
    return sorted(
        list(ARTIFACTS.glob("fase2_*.csv")) + list(ARTIFACTS.glob("fase2_*.json"))
    )


def test_artefatos_agregados_fase2_existem():
    arquivos = _arquivos_fase2()
    assert len(arquivos) >= 7
    nomes = {p.name for p in arquivos}
    for esperado in [
        "fase2_metricas.csv",
        "fase2_lift_orcamento.csv",
        "fase2_calibracao.csv",
        "fase2_resumo.json",
        "fase2_folds.csv",
    ]:
        assert esperado in nomes


def test_artefatos_csv_fase2_sem_colunas_de_id_individual():
    for caminho in _arquivos_fase2():
        if caminho.suffix != ".csv":
            continue
        df = pd.read_csv(caminho)
        proibidas = [
            c for c in df.columns if c in COLUNAS_PROIBIDAS or c.endswith("_id")
        ]
        assert proibidas == [], f"{caminho.name}: {proibidas}"


def test_artefatos_texto_fase2_sem_ids_de_32_hex():
    for caminho in _arquivos_fase2():
        texto = caminho.read_text(encoding="utf-8")
        assert PADRAO_ID_32_HEX.search(texto) is None, caminho.name


def test_resumo_fase2_registra_dois_horizontes_e_decisoes():
    dados = json.loads((ARTIFACTS / "fase2_resumo.json").read_text(encoding="utf-8"))
    assert dados["fase"] == 2
    assert set(dados["resultados_por_horizonte"].keys()) == {"90", "180"}
    for horizonte in ("90", "180"):
        final = dados["resultados_por_horizonte"][horizonte]["final"]
        assert final["adocao"]["decisao"] in {"modelo_adotado", "baseline_vencedor"}
        assert len(final["adocao"]["criterios"]) == 4
        assert final["bootstrap"]["n_reamostragens"] >= 500
    assert dados["commit_realizado"] is False
    assert dados["push_realizado"] is False
    assert dados["fase3_iniciada"] is False
