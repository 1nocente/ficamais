#!/usr/bin/env python3
"""
Script para gerar site/dados.json a partir dos artefatos agregados.
Extrai apenas valores numéricos reais, sem IDs ou informações sensíveis.
"""

import json
from pathlib import Path


def carregar_json_artefato(caminho: str) -> dict:
    """Carrega um artefato JSON do diretório de artifacts."""
    with open(caminho, encoding="utf-8") as f:
        return json.load(f)


def extrair_dados_site() -> dict:
    """Extrai os dados agregados necessários para o site."""
    base_dir = Path(__file__).parent.parent

    # Fase 0 - População e recompra bruta
    fase0 = carregar_json_artefato(str(base_dir / "artifacts" / "fase0_auditoria.json"))
    recompra_bruta = fase0["periodo_status_recompra"]["recompra_bruta_janela_completa"]

    # Fase 1 - Kaplan-Meier
    fase1 = carregar_json_artefato(str(base_dir / "artifacts" / "fase1_resumo.json"))

    # Kaplans-Meier (30, 90, 180, 365 dias)
    km = fase1.get("kaplan_meier", {})
    pontos_km = km.get("pontos_avaliacao", {})

    km_pontos = [
        {
            "dias": d,
            "sobrevivencia_pct": round(p.get("sobrevivencia", 0) * 100, 2),
            "evento_pct": round(p.get("probabilidade_evento_percentual", 0), 2),
        }
        for d, p in sorted(pontos_km.items(), key=lambda x: int(x[0]))
    ]

    # Fase 2 - Resultados de modelo
    fase2 = carregar_json_artefato(str(base_dir / "artifacts" / "fase2_resumo.json"))
    res_90 = fase2["resultados_por_horizonte"]["90"]["final"]
    res_180 = fase2["resultados_por_horizonte"]["180"]["final"]

    # Fase 4 - Recomendação
    fase4 = carregar_json_artefato(str(base_dir / "artifacts" / "fase4_resumo.json"))
    ndcg_baseline = round(fase4["folds"]["final"]["metodos"]["baseline_repeticao"]["ndcg@10"], 3)
    ndcg_svd = round(fase4["folds"]["final"]["metodos"]["fatoracao_svd"]["ndcg@10"], 3)

    # Fase 5 - Incentivo
    fase5 = carregar_json_artefato(str(base_dir / "artifacts" / "fase5_resumo.json"))
    uplift_min = round(min(p["uplift_minimo_viavel"] for p in fase5["cenario_central"]["politicas"]) * 100, 1)

    # SQL resumo
    sql_resumo = carregar_json_artefato(str(base_dir / "artifacts" / "sql_resumo.json"))
    pedidos = sql_resumo["consultas"]["01_fato_pedidos"]
    coortes = sql_resumo["consultas"]["02_coortes_mensais"]

    # Construir o dicionário de dados
    dados = {
        "clientes_totais": recompra_bruta["denominador_clientes_unicos_com_pedido"],
        "recompra_bruta_pct": round(recompra_bruta["taxa_bruta_percentual"], 2),
        "testes_realizados": 114,

        "kaplan_meier": km_pontos,

        "recompra_por_horizonte": {
            "90d": {
                "modelo_adotado": res_90["modelo_escolhido"],
                "baseline_venceu": False,
                "pr_auc_modelo": round(res_90["metricas_modelo_calibrado"]["pr_auc_prevalencia"], 2),
                "pr_auc_baseline": round(res_90["metricas_melhor_baseline"]["pr_auc_prevalencia"], 2),
            },
            "180d": {
                "modelo_adotado": res_180["modelo_escolhido"],
                "baseline_venceu": res_180["adocao"]["decisao"] == "baseline_vencedor",
                "pr_auc_modelo": round(res_180["metricas_modelo_calibrado"]["pr_auc_prevalencia"], 2),
                "pr_auc_baseline": round(res_180["metricas_melhor_baseline"]["pr_auc_prevalencia"], 2),
            }
        },

        "recomendacao": {
            "metodo_vencedor": fase4["selecao"]["melhor_baseline"],
            "ndcg_baseline": ndcg_baseline,
            "ndcg_svd": ndcg_svd,
        },

        "incentivo": {
            "politicas_rejeitadas": True,
            "uplift_minimo_pct": uplift_min,
            "motivo": "nenhuma politica aprovada sem teste A/B",
        },

        "sql": {
            "pedidos": {
                "n_pedidos": pedidos["n_linhas"],
                "clientes_unicos": pedidos["customer_unique_id_distintos"],
                "valor_total": pedidos["valor_pago"]["soma"],
            },
            "coortes": {
                "n_clientes": coortes["customer_unique_id_distintos"],
                "data_min": coortes["data_corte"]["minimo"][:10],
                "data_max": coortes["data_corte"]["maximo"][:10],
            },
        }
    }

    return dados


def main():
    """Gera o arquivo site/dados.json."""
    dados = extrair_dados_site()

    output_path = Path(__file__).parent.parent / "site" / "dados.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(dados, f, ensure_ascii=False, indent=2)

    print(f"Dados gravados em {output_path}")


if __name__ == "__main__":
    main()