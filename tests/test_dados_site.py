from scripts.gerar_dados_site import extrair_dados_site


def test_extrair_dados_site():
    """Valida se a extração de dados para o site retorna os valores esperados."""
    dados = extrair_dados_site()

    # Validações básicas de estrutura
    assert "clientes_totais" in dados
    assert "recompra_bruta_pct" in dados
    assert "kaplan_meier" in dados
    assert len(dados["kaplan_meier"]) == 4
    assert "recompra_por_horizonte" in dados
    assert "recomendacao" in dados
    assert "incentivo" in dados
    assert "sql" in dados

    # Validação de valores reais extraídos (conforme artefatos lidos)
    assert dados["clientes_totais"] == 96096
    assert dados["recompra_bruta_pct"] == 3.12  # Fase 0: 2.997 de 96.096 clientes
    assert dados["testes_realizados"] == 114

    # Kaplan-Meier em 365 dias
    km_365 = next(p for p in dados["kaplan_meier"] if p["dias"] == "365")
    assert km_365["evento_pct"] == 3.85

    # Recomendação
    # NDCG@10 do fold final
    assert dados["recomendacao"]["metodo_vencedor"] == "baseline_repeticao"
    assert dados["recomendacao"]["ndcg_baseline"] == 0.441  # Fold final da Fase 4
    assert dados["recomendacao"]["ndcg_svd"] == 0.278

    # SQL
    assert dados["sql"]["pedidos"]["n_pedidos"] == 98207
