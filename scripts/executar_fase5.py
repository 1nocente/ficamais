"""Executa a Fase 5: política de incentivo simulada e desenho A/B.

População: snapshot final de 180 dias (corte 2018-03-01). p0 por
grupo de frequência histórica estimado no snapshot maduro de
2017-09-01 (janela de 180 dias encerrada antes do corte final).
Valor condicional: ticket histórico do cliente com shrinkage
(alpha=2 pedidos) em direção ao ticket médio do treino.
Nenhum efeito de incentivo é estimado dos dados: uplift é premissa
de cenário. Sem randomização, não há alegação causal.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ficamais.incentivo import (
    grade_sensibilidade,
    selecionar_top_fracao,
    tamanho_amostra_ab,
)

ALPHA_TICKET = 2.0


def grupo_frequencia(pedidos: pd.Series) -> pd.Series:
    return pd.cut(
        pedidos, bins=[0, 1, 2, np.inf], labels=["1", "2", "3+"]
    ).astype(str)


def main() -> None:
    treino = pd.read_csv(
        "data/processed/fase1/principal/snapshot_2017-09-01_h180.csv.gz"
    )
    final = pd.read_csv(
        "data/processed/fase1/principal/snapshot_2018-03-01_h180.csv.gz"
    )
    treino["grupo_freq"] = grupo_frequencia(treino["pedidos_historico"])
    taxas = treino.groupby("grupo_freq")["rotulo_recompra"].agg(
        ["mean", "count", "sum"]
    )
    prevalencia_treino = float(treino["rotulo_recompra"].mean())
    # Suavização alpha=50 em direção à prevalência, como nas fases anteriores.
    p0_grupo = {
        grupo: (linha["sum"] + 50 * prevalencia_treino) / (linha["count"] + 50)
        for grupo, linha in taxas.iterrows()
    }
    ticket_treino = float(
        (treino["valor_pago_historico"] / treino["pedidos_historico"]).mean()
    )
    final["grupo_freq"] = grupo_frequencia(final["pedidos_historico"])
    p0 = final["grupo_freq"].map(p0_grupo).to_numpy(dtype=float)
    ticket_cliente = (
        final["valor_pago_historico"] / final["pedidos_historico"]
    ).to_numpy(dtype=float)
    pedidos = final["pedidos_historico"].to_numpy(dtype=float)
    valor_condicional = (
        pedidos * ticket_cliente + ALPHA_TICKET * ticket_treino
    ) / (pedidos + ALPHA_TICKET)
    valor_esperado = p0 * valor_condicional

    rng = np.random.default_rng(42)
    politicas: dict[str, np.ndarray] = {}
    for fracao in (0.01, 0.05, 0.10):
        rotulo = f"top{int(fracao * 100)}pct"
        politicas[f"valor_esperado_{rotulo}"] = selecionar_top_fracao(
            valor_esperado, fracao
        )
        politicas[f"probabilidade_{rotulo}"] = selecionar_top_fracao(p0, fracao)
        politicas[f"aleatoria_{rotulo}"] = selecionar_top_fracao(
            rng.random(len(final)), fracao
        )
    politicas["todos"] = np.ones(len(final), dtype=bool)

    grade = grade_sensibilidade(p0, valor_condicional, politicas)
    Path("artifacts").mkdir(exist_ok=True)
    grade.to_csv("artifacts/fase5_sensibilidade.csv", index=False)

    p0_final = float(final["rotulo_recompra"].mean())
    linhas_ab = []
    for delta_pp in (0.1, 0.2, 0.3, 0.5):
        delta = delta_pp / 100
        n = tamanho_amostra_ab(p0_final, delta)
        linhas_ab.append(
            {
                "taxa_base": p0_final,
                "delta_pontos_percentuais": delta_pp,
                "uplift_relativo": delta / p0_final,
                "clientes_por_braco": n,
                "clientes_total": 2 * n,
                "alpha": 0.05,
                "poder": 0.80,
            }
        )
    pd.DataFrame(linhas_ab).to_csv(
        "artifacts/fase5_tamanho_amostra_ab.csv", index=False
    )

    cenario_central = grade[
        (grade["margem"] == 0.20)
        & (grade["cupom_reais"] == 20.0)
        & (grade["uplift_relativo_assumido"] == 0.25)
    ].sort_values("lucro_incremental_esperado", ascending=False)
    resumo = {
        "fase": 5,
        "natureza": "simulacao sob premissas; sem alegacao causal",
        "populacao_final": len(final),
        "taxa_recompra_final_180d": p0_final,
        "p0_por_grupo_frequencia": {k: float(v) for k, v in p0_grupo.items()},
        "ticket_medio_treino": ticket_treino,
        "cenario_central": {
            "margem": 0.20,
            "cupom_reais": 20.0,
            "uplift_relativo_assumido": 0.25,
            "politicas": cenario_central.to_dict(orient="records"),
        },
        "desenho_ab": linhas_ab,
        "decisao": (
            "nenhuma politica aprovada para producao sem teste A/B; "
            "segmentar por valor esperado domina aleatoria nos cenarios, "
            "mas o lucro depende do uplift real desconhecido"
        ),
    }
    with open("artifacts/fase5_resumo.json", "w", encoding="utf-8") as fh:
        json.dump(resumo, fh, ensure_ascii=False, indent=2)
    manifest_path = Path("artifacts/run_manifest.json")
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else {}
    )
    manifest["fase5"] = {
        "script": "scripts/executar_fase5.py",
        "decisao": resumo["decisao"],
        "artefatos": [
            "artifacts/fase5_resumo.json",
            "artifacts/fase5_sensibilidade.csv",
            "artifacts/fase5_tamanho_amostra_ab.csv",
        ],
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(cenario_central[["politica", "lucro_incremental_esperado", "uplift_minimo_viavel"]].to_string(index=False))
    print(pd.DataFrame(linhas_ab).to_string(index=False))


if __name__ == "__main__":
    main()
