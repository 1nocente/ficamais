"""Testes de privacidade dos artefatos agregados da Fase 1 (sem data/raw/)."""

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


def _arquivos_fase1():
    return sorted(
        list(ARTIFACTS.glob("fase1_*.csv")) + list(ARTIFACTS.glob("fase1_*.json"))
    )


def test_artefatos_agregados_existem():
    arquivos = _arquivos_fase1()
    assert len(arquivos) >= 8
    nomes = {p.name for p in arquivos}
    for esperado in [
        "fase1_resumo.json",
        "fase1_reconciliacao.json",
        "fase1_coortes.csv",
        "fase1_rfm_baseline.csv",
        "fase1_kaplan_meier.csv",
        "fase1_km_pontos.csv",
        "fase1_sensibilidade_delivered_coortes.csv",
        "fase1_sensibilidade_delivered_km_pontos.csv",
    ]:
        assert esperado in nomes


def test_artefatos_csv_sem_colunas_de_id_individual():
    for caminho in _arquivos_fase1():
        if caminho.suffix != ".csv":
            continue
        df = pd.read_csv(caminho)
        proibidas = [
            c for c in df.columns if c in COLUNAS_PROIBIDAS or c.endswith("_id")
        ]
        assert proibidas == [], f"{caminho.name}: {proibidas}"


def test_artefatos_texto_sem_ids_de_32_hex():
    for caminho in _arquivos_fase1():
        texto = caminho.read_text(encoding="utf-8")
        assert PADRAO_ID_32_HEX.search(texto) is None, caminho.name


def test_resumo_json_nao_tem_valores_individuais():
    dados = json.loads((ARTIFACTS / "fase1_resumo.json").read_text(encoding="utf-8"))
    assert dados["fase"] == "1"
    assert dados["fato"]["n_pedidos"] == 99441
    assert dados["kaplan_meier"]["eventos_em_t0"] > 0
    assert "sensibilidade_delivered" in dados
