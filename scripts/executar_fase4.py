"""Executa a Fase 4: recomendação de categoria em 180 dias.

Folds temporais iguais aos das Fases 2/3 (horizonte 180d): seleção A
(teste 2017-12-01), seleção B (teste 2018-02-01) e final
(teste 2018-03-01). Melhor baseline e melhor candidato são escolhidos
só na seleção, por NDCG@10 médio (desempate Recall@10); o final é
avaliado uma vez. Estatísticas de cada método usam apenas pedidos
até o corte de teste do fold, cuja janela de alvo de treino termina
antes do corte seguinte por construção dos folds.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ficamais.recomendacao import (
    KS,
    avaliar,
    bootstrap_diferenca,
    escores_item_item,
    escores_svd,
    historico_e_alvo,
    popularidade,
    recomendar_popularidade,
    recomendar_repeticao,
    recomendar_transicao,
    top_k_por_escore,
    transicoes,
)

FOLDS = {
    "A": "2017-12-01",
    "B": "2018-02-01",
    "final": "2018-03-01",
}
BASELINES = ["baseline_popularidade", "baseline_repeticao", "baseline_transicao"]
CANDIDATOS = ["item_item_cosseno", "fatoracao_svd"]
METODOS = BASELINES + CANDIDATOS


def recomendacoes_do_fold(fato: pd.DataFrame, corte: pd.Timestamp, populacao):
    historico, alvo, ultima = historico_e_alvo(fato, corte)
    pop = popularidade(historico)
    contagem_transicao = transicoes(fato, corte)
    recs: dict[str, dict[str, list[str]]] = {m: {} for m in METODOS}
    fallback_transicao = 0
    for cliente in populacao:
        contagens = historico.get(cliente, {})
        recs["baseline_popularidade"][cliente] = recomendar_popularidade(pop)
        recs["baseline_repeticao"][cliente] = recomendar_repeticao(contagens, pop)
        lista, fallback = recomendar_transicao(
            ultima.get(cliente), contagem_transicao, pop
        )
        recs["baseline_transicao"][cliente] = lista
        fallback_transicao += int(fallback)
    for nome, funcao in [
        ("item_item_cosseno", escores_item_item),
        ("fatoracao_svd", escores_svd),
    ]:
        clientes, escores = funcao(historico, pop)
        por_cliente = top_k_por_escore(escores, clientes, pop, pop)
        for cliente in populacao:
            recs[nome][cliente] = por_cliente.get(cliente, pop[:10])
    # Variante diagnóstica: melhor baseline sem categorias já compradas.
    recs["baseline_repeticao_sem_compradas"] = {
        cliente: [
            c
            for c in pop
            if c not in historico.get(cliente, {})
        ][:10]
        for cliente in populacao
    }
    info = {
        "n_categorias": len(pop),
        "fallback_transicao_frac": fallback_transicao / max(len(populacao), 1),
        "cold_start_frac": float(
            sum(1 for c in populacao if not historico.get(c)) / max(len(populacao), 1)
        ),
    }
    return recs, alvo, pop, historico, info


def main() -> None:
    fato = pd.read_pickle("data/processed/fase1/fato_pedidos.pkl.gz")
    fato["order_purchase_timestamp"] = pd.to_datetime(
        fato["order_purchase_timestamp"]
    )
    resultados: dict[str, dict] = {}
    por_cliente_final: dict[str, dict] = {}
    linhas_metricas = []
    for nome_fold, corte_str in FOLDS.items():
        corte = pd.Timestamp(corte_str)
        snapshot = pd.read_csv(
            f"data/processed/fase1/principal/snapshot_{corte_str}_h180.csv.gz"
        )
        populacao = snapshot["customer_unique_id"].astype(str).tolist()
        recs, alvo, pop, historico, info = recomendacoes_do_fold(
            fato, corte, populacao
        )
        resultados[nome_fold] = {"corte": corte_str, **info, "metodos": {}}
        for metodo, recomendacoes in recs.items():
            medias, por_cliente = avaliar(recomendacoes, alvo, populacao, pop)
            resultados[nome_fold]["metodos"][metodo] = medias
            if nome_fold == "final":
                por_cliente_final[metodo] = por_cliente
            for k in KS:
                linhas_metricas.append(
                    {
                        "fold": nome_fold,
                        "corte": corte_str,
                        "metodo": metodo,
                        "k": k,
                        "recall": medias[f"recall@{k}"],
                        "precision": medias[f"precision@{k}"],
                        "ndcg": medias[f"ndcg@{k}"],
                        "hitrate": medias[f"hitrate@{k}"],
                        "map@10": medias["map@10"],
                        "cobertura_top10": medias["cobertura_top10"],
                        "novidade_media": medias["novidade_media"],
                        "n_recompradores": int(medias["n_recompradores"]),
                        "n_populacao": int(medias["n_populacao"]),
                    }
                )
        if nome_fold == "final":
            snapshot_idx = snapshot.set_index(
                snapshot["customer_unique_id"].astype(str)
            )
            recortes = []
            grupos = {
                "compra_unica": snapshot_idx["compra_unica_ate_corte"].astype(bool),
                "ja_recorrente": snapshot_idx["ja_recorrente_ate_corte"].astype(bool),
                "incidente_observado": snapshot_idx["grupo_cliente"]
                == "incidente_observado",
                "prevalente": snapshot_idx["grupo_cliente"] != "incidente_observado",
                "com_historico_categoria": pd.Series(
                    {c: bool(historico.get(c)) for c in populacao}
                ),
                "cold_start": pd.Series(
                    {c: not historico.get(c) for c in populacao}
                ),
            }
            for nome_grupo, mascara in grupos.items():
                membros = [c for c in populacao if bool(mascara.get(c, False))]
                for metodo in METODOS:
                    medias, _ = avaliar(recs[metodo], alvo, membros, pop)
                    recortes.append(
                        {
                            "recorte": nome_grupo,
                            "metodo": metodo,
                            "n_populacao": len(membros),
                            "n_recompradores": int(medias["n_recompradores"]),
                            "recall@10": medias.get("recall@10", 0.0),
                            "ndcg@10": medias.get("ndcg@10", 0.0),
                            "hitrate@10": medias.get("hitrate@10", 0.0),
                        }
                    )
            pd.DataFrame(recortes).to_csv(
                "artifacts/fase4_recortes.csv", index=False
            )
        print(f"fold {nome_fold} ({corte_str}) concluído", flush=True)

    def media_selecao(metodo: str, metrica: str) -> float:
        return float(
            sum(resultados[f]["metodos"][metodo][metrica] for f in ("A", "B")) / 2
        )

    melhor_baseline = max(
        BASELINES, key=lambda m: (media_selecao(m, "ndcg@10"), media_selecao(m, "recall@10"))
    )
    melhor_candidato = max(
        CANDIDATOS, key=lambda m: (media_selecao(m, "ndcg@10"), media_selecao(m, "recall@10"))
    )
    boot_ndcg = bootstrap_diferenca(
        por_cliente_final[melhor_candidato],
        por_cliente_final[melhor_baseline],
        "ndcg@10",
    )
    boot_recall = bootstrap_diferenca(
        por_cliente_final[melhor_candidato],
        por_cliente_final[melhor_baseline],
        "recall@10",
    )
    final = resultados["final"]["metodos"]
    criterios = {
        "1_selecao_ndcg_supera_baseline": media_selecao(melhor_candidato, "ndcg@10")
        > media_selecao(melhor_baseline, "ndcg@10"),
        "2_final_ndcg_ic95_inf_positivo": boot_ndcg["ic95_inf"] > 0,
        "3_final_recall_nao_pior": final[melhor_candidato]["recall@10"]
        >= final[melhor_baseline]["recall@10"],
        "4_cobertura_minima_50pct_baseline": final[melhor_candidato]["cobertura_top10"]
        >= 0.5 * final[melhor_baseline]["cobertura_top10"],
    }
    adotado = all(criterios.values())
    resumo = {
        "fase": 4,
        "horizonte_dias": 180,
        "alvo": "categorias compradas em (corte, corte+180 dias]",
        "folds": resultados,
        "selecao": {
            "melhor_baseline": melhor_baseline,
            "melhor_candidato": melhor_candidato,
            "ndcg@10_medio": {m: media_selecao(m, "ndcg@10") for m in METODOS},
            "recall@10_medio": {m: media_selecao(m, "recall@10") for m in METODOS},
        },
        "bootstrap_final": {"ndcg@10": boot_ndcg, "recall@10": boot_recall},
        "criterios_adocao": criterios,
        "decisao": (
            f"candidato adotado: {melhor_candidato}"
            if adotado
            else f"baseline vencedor: {melhor_baseline} (candidato rejeitado)"
        ),
    }
    Path("artifacts").mkdir(exist_ok=True)
    pd.DataFrame(linhas_metricas).to_csv(
        "artifacts/fase4_metricas.csv", index=False
    )
    pd.DataFrame(
        [
            {"metrica": "ndcg@10", **boot_ndcg},
            {"metrica": "recall@10", **boot_recall},
        ]
    ).to_csv("artifacts/fase4_bootstrap.csv", index=False)
    with open("artifacts/fase4_resumo.json", "w", encoding="utf-8") as fh:
        json.dump(resumo, fh, ensure_ascii=False, indent=2)
    manifest_path = Path("artifacts/run_manifest.json")
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else {}
    )
    manifest["fase4"] = {
        "script": "scripts/executar_fase4.py",
        "decisao": resumo["decisao"],
        "artefatos": [
            "artifacts/fase4_resumo.json",
            "artifacts/fase4_metricas.csv",
            "artifacts/fase4_recortes.csv",
            "artifacts/fase4_bootstrap.csv",
        ],
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"decisao": resumo["decisao"], "criterios": criterios}, indent=2))


if __name__ == "__main__":
    main()
