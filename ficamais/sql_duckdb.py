"""Conexão e execução de consultas DuckDB para a Fase 6.

Regra do projeto: artefato versionado é agregado, sem IDs. Por isso o
resumo gerado aqui contém apenas contagens, somas, taxas e médias por
consulta — nunca linhas individuais nem identificadores.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
from duckdb import DuckDBPyConnection

COLUNAS_ID = {"order_id", "customer_id", "customer_unique_id"}


def conectar() -> DuckDBPyConnection:
    """Cria conexão em memória com DuckDB."""
    return duckdb.connect(database=":memory:")


def executar_sql(
    conexao: DuckDBPyConnection,
    caminho_sql: str | Path,
    data_raw: str = "data/raw",
) -> pd.DataFrame:
    """Executa um arquivo .sql substituindo {data_raw} e retorna DataFrame."""
    caminho = Path(caminho_sql)
    if not caminho.exists():
        raise FileNotFoundError(f"Arquivo SQL não encontrado: {caminho}")
    sql = caminho.read_text(encoding="utf-8").replace("{data_raw}", data_raw)
    return conexao.execute(sql).df()


def resumir_agregado(df: pd.DataFrame) -> dict[str, Any]:
    """Resume um DataFrame em agregados seguros para versionar (sem IDs)."""
    resumo: dict[str, Any] = {"n_linhas": len(df)}
    for coluna in df.columns:
        if coluna in COLUNAS_ID:
            resumo[f"{coluna}_distintos"] = int(df[coluna].nunique())
        elif pd.api.types.is_numeric_dtype(df[coluna]):
            serie = df[coluna].dropna()
            if len(serie):
                resumo[coluna] = {
                    "soma": round(float(serie.sum()), 2),
                    "media": round(float(serie.mean()), 4),
                    "minimo": round(float(serie.min()), 4),
                    "maximo": round(float(serie.max()), 4),
                }
        elif pd.api.types.is_datetime64_any_dtype(df[coluna]):
            serie = df[coluna].dropna()
            if len(serie):
                resumo[coluna] = {"minimo": str(serie.min()), "maximo": str(serie.max())}
        else:
            resumo[coluna] = {
                str(k): int(v) for k, v in df[coluna].value_counts().head(10).items()
            }
    return resumo


def salvar_json(dados: dict[str, Any], caminho: str | Path) -> None:
    """Salva dicionário como JSON com indentação."""
    destino = Path(caminho)
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps(dados, ensure_ascii=False, indent=2), encoding="utf-8")


def executar_consultas_sql(
    diretorio_sql: str | Path = "sql",
    data_raw: str = "data/raw",
) -> dict[str, Any]:
    """Executa todas as consultas .sql e retorna resumo somente agregado."""
    conexao = conectar()
    resumo: dict[str, Any] = {
        "natureza": "agregados das consultas SQL; sem IDs nem linhas individuais",
        "consultas": {},
    }
    diretorio = Path(diretorio_sql)
    if not diretorio.exists():
        return resumo
    for sql_arquivo in sorted(diretorio.glob("*.sql")):
        nome = sql_arquivo.stem
        try:
            df = executar_sql(conexao, sql_arquivo, data_raw)
        except (duckdb.Error, OSError) as erro:
            resumo["consultas"][nome] = {"erro": str(erro)}
            continue
        if nome == "03_resumo_recompra":
            resumo["consultas"][nome] = {
                "n_linhas": len(df),
                "grupos": df.to_dict(orient="records"),
            }
        else:
            resumo["consultas"][nome] = resumir_agregado(df)
    return resumo
