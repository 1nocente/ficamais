"""Módulo de carregamento de dados e artefatos para o dashboard Streamlit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def carregar_json_artefato(nome_arquivo: str) -> dict[str, Any]:
    """Carrega um arquivo JSON da pasta artifacts de forma segura."""
    caminho = Path("artifacts") / nome_arquivo
    if not caminho.exists():
        return {}
    try:
        return json.loads(caminho.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def carregar_todas_fases() -> dict[str, Any]:
    """Carrega resumos de todas as fases concluídas."""
    return {
        "fase1": carregar_json_artefato("fase1_resumo.json"),
        "fase2": carregar_json_artefato("fase2_resumo.json"),
        "fase3": carregar_json_artefato("fase3_resumo.json"),
        "fase4": carregar_json_artefato("fase4_resumo.json"),
        "fase5": carregar_json_artefato("fase5_resumo.json"),
        "sql": carregar_json_artefato("sql_resumo.json"),
        "manifest": carregar_json_artefato("run_manifest.json"),
    }


def obter_tabela_politicas(fase5_dados: dict[str, Any]) -> pd.DataFrame:
    """Extrai tabela de políticas simuladas da Fase 5."""
    if not fase5_dados or "cenario_central" not in fase5_dados:
        return pd.DataFrame()

    politicas = fase5_dados["cenario_central"].get("politicas", [])
    if not politicas:
        return pd.DataFrame()

    df: pd.DataFrame = pd.DataFrame(politicas)
    colunas_renomeadas = {
        "politica": "Política",
        "n_ofertados": "Clientes Ofertados",
        "compras_incrementais_esperadas": "Compras Incrementais Esperadas",
        "receita_incremental_esperada": "Receita Incremental (R$)",
        "custo_cupom_esperado": "Custo Cupom (R$)",
        "lucro_incremental_esperado": "Lucro Incremental (R$)",
        "lucro_por_ofertado": "Lucro / Ofertado (R$)",
        "roi_cupom": "ROI Cupom (%)",
        "uplift_minimo_viavel": "Uplift Mínimo Viável",
    }
    df = df.rename(columns=colunas_renomeadas)
    if "ROI Cupom (%)" in df.columns:
        df["ROI Cupom (%)"] = df["ROI Cupom (%)"] * 100
    if "Uplift Mínimo Viável" in df.columns:
        df["Uplift Mínimo Viável"] = df["Uplift Mínimo Viável"] * 100

    cols = [
        "Política",
        "Clientes Ofertados",
        "Compras Incrementais Esperadas",
        "Receita Incremental (R$)",
        "Custo Cupom (R$)",
        "Lucro Incremental (R$)",
        "Lucro / Ofertado (R$)",
        "ROI Cupom (%)",
        "Uplift Mínimo Viável",
    ]
    cols_existentes = [c for c in cols if c in df.columns]
    return df[cols_existentes]


def obter_desenho_ab(fase5_dados: dict[str, Any]) -> pd.DataFrame:
    """Extrai tabela de dimensionamento de teste A/B da Fase 5."""
    if not fase5_dados or "desenho_ab" not in fase5_dados:
        return pd.DataFrame()

    ab_dados = fase5_dados.get("desenho_ab", [])
    if not ab_dados:
        return pd.DataFrame()

    df: pd.DataFrame = pd.DataFrame(ab_dados)
    colunas_renomeadas = {
        "taxa_base": "Taxa Base (p0)",
        "delta_pontos_percentuais": "Delta (pp)",
        "uplift_relativo": "Uplift Relativo (%)",
        "clientes_por_braco": "Clientes / Braço",
        "clientes_total": "Total Clientes",
        "alpha": "Alpha (α)",
        "poder": "Poder (1-β)",
    }
    df = df.rename(columns=colunas_renomeadas)
    if "Taxa Base (p0)" in df.columns:
        df["Taxa Base (p0)"] = df["Taxa Base (p0)"] * 100
    if "Uplift Relativo (%)" in df.columns:
        df["Uplift Relativo (%)"] = df["Uplift Relativo (%)"] * 100

    cols = [
        "Delta (pp)",
        "Uplift Relativo (%)",
        "Taxa Base (p0)",
        "Clientes / Braço",
        "Total Clientes",
        "Alpha (α)",
        "Poder (1-β)",
    ]
    cols_existentes = [c for c in cols if c in df.columns]
    return df[cols_existentes]
