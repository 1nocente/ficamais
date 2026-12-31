"""Executa as consultas SQL da Fase 6 e gera artefato somente agregado."""

from __future__ import annotations

import json
from pathlib import Path

from ficamais.sql_duckdb import executar_consultas_sql, salvar_json


def main() -> None:
    resumo = executar_consultas_sql("sql", "data/raw")
    salvar_json(resumo, "artifacts/sql_resumo.json")

    manifest_path = Path("artifacts/run_manifest.json")
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["fase6_sql"] = {
            "script": "scripts/executar_sql.py",
            "artefatos": ["artifacts/sql_resumo.json"],
            "consultas": sorted(resumo.get("consultas", {})),
        }
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print("SQL executado. Artefato agregado: artifacts/sql_resumo.json")


if __name__ == "__main__":
    main()
