"""FicaMais — Dashboard Público Streamlit (Fase 6).

Lê artefatos auditados das Fases 1–5 e camada SQL DuckDB.
Tema escuro, em português, sem alegação causal.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ficamais.app_dados import (
    carregar_todas_fases,
    obter_desenho_ab,
    obter_tabela_politicas,
)
from ficamais.politica import classificar_cliente

# Configuração da página
st.set_page_config(
    page_title="FicaMais — Retenção, Recompra, Valor Futuro",
    page_icon="↩",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Tema escuro via CSS
st.markdown(
    """
    <style>
    .stApp { background-color: #0a0a0a; color: #fafafa; }
    .css-1d391kg { background-color: #111111; }
    .stMetric { background-color: #1e1e1e; padding: 1rem; border-radius: 0.5rem; border: 1px solid #262626; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] { background-color: #1e1e1e; border-radius: 4px 4px 0 0; color: #a3a3a3; }
    .stTabs [aria-selected="true"] { background-color: #1a1a1a; color: #fafafa; }
    h1, h2, h3 { color: #fafafa; }
    .stAlert { background-color: #1a1a1a; border: 1px solid #262626; }
    div[data-testid="stExpander"] details { background-color: #111111; border: 1px solid #262626; }
    .stDataFrame { background-color: #111111; }
    .css-1v0mbdw { background-color: #111111; }
    </style>
    """,
    unsafe_allow_html=True,
)

# Cor de destaque para elementos interativos
COR_DESTACE = "#d94a2b"
st.markdown(
    f"""
    <style>
    .stButton > button {{ background-color: {COR_DESTACE}; color: #fff; border: none; }}
    .stButton > button:hover {{ background-color: #b83e24; }}
    .st-download-button > button {{ background-color: {COR_DESTACE}; color: #fff; }}
    </style>
    """,
    unsafe_allow_html=True,
)

# Cache de carregamento de dados
@st.cache_data(show_spinner="Carregando artefatos auditados...")
def carregar_dados() -> dict[str, Any]:
    return carregar_todas_fases()


dados = carregar_dados()
fase1 = dados.get("fase1", {})
fase2 = dados.get("fase2", {})
fase3 = dados.get("fase3", {})
fase4 = dados.get("fase4", {})
fase5 = dados.get("fase5", {})
sql_dados = dados.get("sql", {})
manifest = dados.get("manifest", {})

# Sidebar
with st.sidebar:
    st.title("↩ FicaMais")
    st.caption("Dashboard público — Fase 6")
    st.markdown("---")

    st.markdown("### Status das Fases")
    fases_status = {
        "Fase 0": "Auditoria de Dados",
        "Fase 1": "Coortes, Baselines, Kaplan-Meier",
        "Fase 2": "Recompra Calibrada 90/180d",
        "Fase 3": "Valor Futuro Esperado (CLV)",
        "Fase 4": "Recomendação de Categoria",
        "Fase 5": "Política de Incentivo (Simulação)",
        "Fase 6": "Dashboard Público (Atual)",
    }
    for k, v in fases_status.items():
        if k in ["Fase 6"]:
            st.markdown(f"**{k}** — {v} 🟢")
        elif k in ["Fase 0", "Fase 1", "Fase 2", "Fase 3", "Fase 4", "Fase 5"]:
            st.markdown(f"{k} — {v} ✅")
        else:
            st.markdown(f"{k} — {v} ⏳")

    st.markdown("---")
    st.markdown("**Dados:** Olist Brazilian E-commerce (público)")
    st.markdown("**Validação:** Temporal, point-in-time")
    st.markdown("**Sem alegação causal sem randomização**")

# Título principal
st.title("↩ FicaMais")
st.subheader("Retenção, Recompra, Valor Futuro e Políticas de Incentivo no E-commerce Brasileiro")
st.info(
    "Dashboard público da Fase 6 lendo **apenas artefatos agregados** (artifacts/*.json) "
    "e camada SQL DuckDB (quando dados brutos disponíveis localmente). "
    "Não há modelo treinado serializado nem resultados com a base Olist completa. "
    "Valores são de auditoria e simulação. **Simulação não é efeito causal**."
)

# Abas principais
aba_visao, aba_recompra, aba_valor_rec, aba_politicas, aba_sql = st.tabs([
    "📊 Visão Geral",
    "📈 Recompra & Kaplan-Meier",
    "💰 Valor & Recomendação",
    "🎁 Políticas de Incentivo",
    "🗄️ Camada SQL DuckDB",
])

# ============================================================
# ABA 1: VISÃO GERAL
# ============================================================
with aba_visao:
    st.markdown("## Visão Geral do Projeto")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        if fase1 and "fato" in fase1:
            n_pedidos = fase1["fato"].get("n_pedidos", 0)
            st.metric("Pedidos (Fase 1)", f"{n_pedidos:,}")

    with col2:
        if fase1 and "kaplan_meier" in fase1:
            n_clientes = fase1["kaplan_meier"].get("clientes", 0)
            st.metric("Clientes (KM)", f"{n_clientes:,}")

    with col3:
        if fase5 and "populacao_final" in fase5:
            pop = fase5.get("populacao_final", 0)
            st.metric("População Fase 5", f"{pop:,}")

    with col4:
        if fase3 and "versoes" in fase3:
            versao = fase3["versoes"].get("ficamais", "—")
            st.metric("Versão FicaMais", versao)

    st.markdown("---")

    # Resumo das decisões
    st.markdown("### Decisões Principais por Fase")

    decisoes = [
        ("Fase 1", "Coortes mensais com censura explícita; Baselines RFM/Frequência/Recência; Kaplan-Meier puro"),
        ("Fase 2 (90d)", "✅ Modelo logístico calibrado **adotado** (supera baseline frequência)"),
        ("Fase 2 (180d)", "❌ Modelo **rejeitado** — Baseline RFM venceu"),
        ("Fase 3", "Modelo duas-partes (P(recompra) × E[valor|recompra]) vs Regressão direta; Baselines transparentes"),
        ("Fase 4", "Baseline repetição vence candidatos (Markov, SVD, Item-Item) — NDCG@10 e Recall@10"),
        ("Fase 5", "10 políticas simuladas; **nenhuma aprovada para produção** sem teste A/B; Segmentar por valor esperado domina aleatória"),
    ]

    for fase, desc in decisoes:
        st.markdown(f"**{fase}:** {desc}")

    # Métricas chave
    st.markdown("### Métricas-Chave (Auditadas)")

    cols = st.columns(3)
    with cols[0]:
        st.markdown("#### Recompra (Fase 1)")
        if fase1 and "baselines_por_horizonte" in fase1:
            b90 = fase1["baselines_por_horizonte"]["90"]["global"]
            b180 = fase1["baselines_por_horizonte"]["180"]["global"]
            st.metric("Taxa 90d (global)", f"{b90.get('taxa_percentual', 0):.2f}%")
            st.metric("Taxa 180d (global)", f"{b180.get('taxa_percentual', 0):.2f}%")
            st.caption("Unidade: cliente × corte. Censura explícita.")

    with cols[1]:
        st.markdown("#### Kaplan-Meier")
        if fase1 and "kaplan_meier" in fase1:
            km = fase1["kaplan_meier"]["pontos_avaliacao"]
            st.metric("P(evento) 30d", f"{km['30']['probabilidade_evento_percentual']:.2f}%")
            st.metric("P(evento) 90d", f"{km['90']['probabilidade_evento_percentual']:.2f}%")
            st.metric("P(evento) 180d", f"{km['180']['probabilidade_evento_percentual']:.2f}%")
            st.metric("P(evento) 365d", f"{km['365']['probabilidade_evento_percentual']:.2f}%")
            st.caption("Curva de sobrevivência pura, sem modelo paramétrico.")

    with cols[2]:
        st.markdown("#### Simulação Fase 5")
        if fase5 and "cenario_central" in fase5:
            cen = fase5["cenario_central"]
            st.metric("Margem assumida", f"{cen['margem']*100:.0f}%")
            st.metric("Cupom (R$)", f"R$ {cen['cupom_reais']:.0f}")
            st.metric("Uplift relativo assumido", f"{cen['uplift_relativo_assumido']*100:.0f}%")
            st.metric("p0 (180d)", f"{fase5.get('taxa_recompra_final_180d', 0)*100:.2f}%")
            st.caption("Lucro incremental depende de uplift real desconhecido.")

    # Detalhes do manifesto
    with st.expander("📋 Manifesto de Execução (run_manifest.json)"):
        if manifest:
            st.json(manifest, expanded=False)
        else:
            st.caption("Manifesto não encontrado.")

# ============================================================
# ABA 2: RECOMPRA & KAPLAN-MEIER
# ============================================================
with aba_recompra:
    st.markdown("## Recompra & Kaplan-Meier (Fase 1)")

    if not fase1 or "baselines_por_horizonte" not in fase1:
        st.warning("Dados da Fase 1 não carregados.")
    else:
        # Kaplan-Meier Curve
        st.markdown("### Curva de Kaplan-Meier — Sobrevivência até Recompra")
        if "kaplan_meier" in fase1 and "pontos_avaliacao" in fase1["kaplan_meier"]:
            km_pontos = fase1["kaplan_meier"]["pontos_avaliacao"]

            df_km = pd.DataFrame([
                {
                    "Tempo (dias)": int(tempo),
                    "Sobrevivência S(t)": p["sobrevivencia"],
                    "P(Evento ≤ t)": p["probabilidade_evento"],
                    "CI S(t) Inf": p["ci_sobrevivencia_inferior"],
                    "CI S(t) Sup": p["ci_sobrevivencia_superior"],
                    "Pop. em Risco": p["populacao_em_risco"],
                    "Eventos Acum.": p["eventos_acumulados"],
                }
                for tempo, p in km_pontos.items()
            ])

            fig_km = go.Figure()
            fig_km.add_trace(go.Scatter(
                x=df_km["Tempo (dias)"],
                y=df_km["Sobrevivência S(t)"],
                mode="lines+markers",
                name="Sobrevivência S(t)",
                line={"color": "#00d4aa", "width": 3},
            ))
            fig_km.add_trace(go.Scatter(
                x=df_km["Tempo (dias)"],
                y=df_km["CI S(t) Sup"],
                mode="lines",
                name="IC 95% Sup",
                line={"color": "#00d4aa", "width": 1, "dash": "dot"},
                showlegend=False,
            ))
            fig_km.add_trace(go.Scatter(
                x=df_km["Tempo (dias)"],
                y=df_km["CI S(t) Inf"],
                mode="lines",
                name="IC 95% Inf",
                fill="tonexty",
                fillcolor="rgba(0, 212, 170, 0.1)",
                line={"color": "#00d4aa", "width": 1, "dash": "dot"},
                showlegend=False,
            ))
            fig_km.update_layout(
                template="plotly_dark",
                xaxis_title="Dias desde primeira compra",
                yaxis_title="Probabilidade de Sobrevivência",
                yaxis={"range": [0.95, 1.0]},
                height=400,
            )
            st.plotly_chart(fig_km, use_container_width=True)

            st.caption(
                f"Clientes: {fase1['kaplan_meier']['clientes']:,} | "
                f"Eventos: {fase1['kaplan_meier']['eventos']:,} | "
                f"Censurados: {fase1['kaplan_meier']['censurados']:,}"
            )

        st.markdown("---")

        # Baselines por horizonte
        st.markdown("### Taxas de Recompra por Horizonte (Baselines Fase 1)")

        col_horizonte = st.selectbox("Horizonte", ["90", "180"], index=1)
        baselines = fase1["baselines_por_horizonte"][col_horizonte]

        # Métricas globais
        g = baselines["global"]
        cols = st.columns(4)
        cols[0].metric("Clientes Totais (obs.)", f"{g['clientes_totais']:,}")
        cols[1].metric("Clientes Únicos", f"{g['clientes_unicos']:,}")
        cols[2].metric("Positivos", f"{g['positivos']:,}")
        cols[3].metric("Taxa Global", f"{g.get('taxa_percentual', 0):.3f}%")
        st.caption(f"IC Wilson 95%: [{g.get('wilson_inferior',0)*100:.3f}%, {g.get('wilson_superior',0)*100:.3f}%]")

        # Tabelas por dimensão
        dimensoes = {
            "Por Frequência": "por_frequencia",
            "Por Recência": "por_recencia",
            "Por Compra Única vs Recorrente": "por_compra_unica",
        }

        for titulo, chave in dimensoes.items():
            if chave in baselines:
                st.markdown(f"#### {titulo}")
                dim_dados = baselines[chave]
                rows = []
                for grupo, vals in dim_dados.items():
                    rows.append({
                        "Grupo": grupo,
                        "Clientes Totais": vals.get("clientes_totais", 0),
                        "Clientes Únicos": vals.get("clientes_unicos", 0),
                        "Clientes Maduros": vals.get("clientes_maduros", 0),
                        "Positivos": vals.get("positivos", 0),
                        "Taxa (%)": round(vals.get("taxa_percentual", 0), 3),
                        "Wilson Inf (%)": round(vals.get("wilson_inferior", 0) * 100, 3),
                        "Wilson Sup (%)": round(vals.get("wilson_superior", 0) * 100, 3),
                    })
                df_dim = pd.DataFrame(rows)
                st.dataframe(df_dim, use_container_width=True, hide_index=True)

        # Sensibilidade Delivered
        with st.expander("🔍 Sensibilidade: Apenas Status 'Delivered'"):
            if "sensibilidade_delivered" in fase1 and "baselines_por_horizonte" in fase1["sensibilidade_delivered"]:
                sens = fase1["sensibilidade_delivered"]["baselines_por_horizonte"][col_horizonte]
                g_sens = sens["global"]
                st.markdown(f"**Global (Delivered):** Taxa = {g_sens.get('taxa_percentual', 0):.3f}% "
                            f"(IC Wilson: [{g_sens.get('wilson_inferior',0)*100:.3f}%, {g_sens.get('wilson_superior',0)*100:.3f}%])")
                st.caption("Filtro restrito a pedidos delivered com data de entrega não nula.")

# ============================================================
# ABA 3: VALOR & RECOMENDAÇÃO
# ============================================================
with aba_valor_rec:
    st.markdown("## Valor Futuro Esperado (Fase 3) & Recomendação de Categoria (Fase 4)")

    # --- FASE 3 ---
    st.markdown("### Fase 3 — Valor Futuro Esperado (CLV)")

    if not fase3 or "resultados_por_horizonte" not in fase3:
        st.warning("Dados da Fase 3 não carregados.")
    else:
        # Resumo das decisões Fase 2 mantidas
        if "decisoes_fase2_mantidas" in fase3:
            st.info(
                f"**Decisões Fase 2 mantidas:** "
                f"90d → {fase3['decisoes_fase2_mantidas']['90_dias']}; "
                f"180d → {fase3['decisoes_fase2_mantidas']['180_dias']}"
            )

        for horizonte in ["90", "180"]:
            if horizonte in fase3["resultados_por_horizonte"]:
                res = fase3["resultados_por_horizonte"][horizonte]

                st.markdown(f"#### Horizonte {horizonte} dias")

                # Final metrics
                if res.get("final"):
                    fim = res["final"]
                    cols = st.columns(4)
                    if "mae" in fim:
                        cols[0].metric("MAE", f"R$ {fim['mae']:,.2f}")
                    if "rmse" in fim:
                        cols[1].metric("RMSE", f"R$ {fim['rmse']:,.2f}")
                    if "r2" in fim:
                        cols[2].metric("R²", f"{fim['r2']:.4f}")
                    if "calibracao_global" in fim:
                        cal = fim["calibracao_global"]
                        cols[3].metric("Calibração (Obs/Exp)", f"{cal:.4f}")

                # Bootstrap
                if res.get("bootstrap"):
                    bt = res["bootstrap"]
                    st.caption(
                        f"Bootstrap (n={fase3.get('bootstrap', {}).get('n_reamostragens', '?')}): "
                        f"MAE IC 95% [{bt.get('mae_ci_inferior',0):,.2f}, {bt.get('mae_ci_superior',0):,.2f}] | "
                        f"RMSE IC 95% [{bt.get('rmse_ci_inferior',0):,.2f}, {bt.get('rmse_ci_superior',0):,.2f}]"
                    )

                # Adoção
                if "adocao" in res:
                    adocao = res["adocao"]
                    st.markdown(f"**Decisão de Adoção:** {adocao.get('decisao', '—')}")
                    if "motivo" in adocao:
                        st.caption(f"Motivo: {adocao['motivo']}")

                # Calibração decis
                if "calibracao_decis" in res:
                    cal_dec = res["calibracao_decis"]
                    st.markdown("**Calibração por Decis (Teste Final):**")
                    df_cal = pd.DataFrame(cal_dec)
                    if not df_cal.empty:
                        # Renomear colunas para exibição amigável
                        rename_map = {
                            "decis": "Decis",
                            "n": "N",
                            "media_prevista": "Média Prevista",
                            "media_observada": "Média Observada",
                            "razao_obs_exp": "Razão Obs/Exp",
                            "pct_acumulado": "% Acumulado",
                        }
                        df_cal = df_cal.rename(columns={k: v for k, v in rename_map.items() if k in df_cal.columns})
                        st.dataframe(df_cal, use_container_width=True, hide_index=True)

    st.markdown("---")

    # --- FASE 4 ---
    st.markdown("### Fase 4 — Recomendação de Categoria (Horizonte 180d)")

    if not fase4 or "folds" not in fase4:
        st.warning("Dados da Fase 4 não carregados.")
    else:
        # Decisão final
        if "decisao" in fase4:
            st.info(f"**Decisão:** {fase4['decisao']}")

        if "selecao" in fase4:
            sel = fase4["selecao"]
            st.markdown(f"**Melhor Baseline:** {sel.get('melhor_baseline', '—')}")
            st.markdown(f"**Melhor Candidato:** {sel.get('melhor_candidato', '—')}")

        if "criterios_adocao" in fase4:
            with st.expander("Critérios de Adoção"):
                st.json(fase4["criterios_adocao"])

        # Métricas do fold final
        if "folds" in fase4 and "B" in fase4["folds"]:
            fold_b = fase4["folds"]["B"]
            if "metodos" in fold_b:
                metodos = fold_b["metodos"]

                # Preparar dataframe comparativo
                metricas_chave = ["recall@10", "ndcg@10", "hitrate@10", "map@10", "cobertura_top10", "novidade_media"]
                rows = []
                for nome_metodo, metricas in metodos.items():
                    row = {"Método": nome_metodo}
                    for m in metricas_chave:
                        row[m.upper().replace("@", "@")] = metricas.get(m, 0)
                    rows.append(row)

                df_comp = pd.DataFrame(rows)
                st.markdown("#### Comparativo de Métodos (Fold B — Seleção)")
                st.dataframe(df_comp, use_container_width=True, hide_index=True)

                # Gráfico Recall@10 vs NDCG@10
                fig_rec = px.scatter(
                    df_comp,
                    x="RECALL@10",
                    y="NDCG@10",
                    text="MÉTODO",
                    color="COBERTURA_TOP10",
                    size="NOVIDADE_MEDIA",
                    title="Recall@10 vs NDCG@10 (tamanho = Novidade, cor = Cobertura Top-10)",
                    template="plotly_dark",
                )
                fig_rec.update_traces(textposition="top center")
                fig_rec.update_layout(height=400)
                st.plotly_chart(fig_rec, use_container_width=True)

                # Baseline Repetição detalhes
                if "baseline_repeticao" in metodos:
                    br = metodos["baseline_repeticao"]
                    st.markdown("**Baseline Repetição (Vencedor) — Detalhes:**")
                    cols = st.columns(4)
                    cols[0].metric("Recall@1", f"{br.get('recall@1', 0):.3f}")
                    cols[1].metric("Recall@3", f"{br.get('recall@3', 0):.3f}")
                    cols[2].metric("Recall@5", f"{br.get('recall@5', 0):.3f}")
                    cols[3].metric("Recall@10", f"{br.get('recall@10', 0):.3f}")
                    st.caption(
                        f"N recompradores: {br.get('n_recompradores', 0):.0f} | "
                        f"N população: {br.get('n_populacao', 0):.0f} | "
                        f"Cobertura Top-10: {br.get('cobertura_top10', 0)*100:.1f}%"
                    )

        # Bootstrap final
        if "bootstrap_final" in fase4:
            with st.expander("Bootstrap Final (1000 reamostragens, unidade = cliente)"):
                st.json(fase4["bootstrap_final"])

# ============================================================
# ABA 4: POLÍTICAS DE INCENTIVO
# ============================================================
with aba_politicas:
    st.markdown("## Políticas de Incentivo — Simulação Fase 5")

    if not fase5:
        st.warning("Dados da Fase 5 não carregados.")
    else:
        st.warning(
            "⚠️ **Natureza:** Simulação sob premissas declaradas. "
            "Não há aleatorização → não há efeito causal estimado. "
            "Nenhuma política aprovada para produção sem teste A/B."
        )

        # Parâmetros do cenário central
        if "cenario_central" in fase5:
            cen = fase5["cenario_central"]
            st.markdown("### Cenário Central")
            cols = st.columns(4)
            cols[0].metric("Margem", f"{cen['margem']*100:.0f}%")
            cols[1].metric("Cupom (R$)", f"R$ {cen['cupom_reais']:.0f}")
            cols[2].metric("Uplift Relativo Assumido", f"{cen['uplift_relativo_assumido']*100:.0f}%")
            cols[3].metric("População Final", f"{fase5.get('populacao_final', 0):,}")

            st.caption(
                f"p0 (taxa recompra 180d) = {fase5.get('taxa_recompra_final_180d', 0)*100:.4f}% | "
                f"Ticket médio treino = R$ {fase5.get('ticket_medio_treino', 0):,.2f}"
            )

            # Tabela de políticas
            st.markdown("### 10 Políticas Avaliadas")
            df_pol = obter_tabela_politicas(fase5)
            if not df_pol.empty:
                st.dataframe(
                    df_pol.style.format({
                        "Receita Incremental (R$)": "R$ {:,.2f}",
                        "Custo Cupom (R$)": "R$ {:,.2f}",
                        "Lucro Incremental (R$)": "R$ {:,.2f}",
                        "Lucro / Ofertado (R$)": "R$ {:,.4f}",
                        "ROI Cupom (%)": "{:.2f}%",
                        "Uplift Mínimo Viável": "{:.2f}%",
                        "Compras Incrementais Esperadas": "{:.2f}",
                    }),
                    use_container_width=True,
                    hide_index=True,
                )

                # Gráfico Lucro por Ofertado
                fig_pol = px.bar(
                    df_pol,
                    x="Política",
                    y="Lucro / Ofertado (R$)",
                    color="Lucro / Ofertado (R$)",
                    color_continuous_scale="RdYlGn",
                    title="Lucro Incremental Esperado por Cliente Ofertado",
                    template="plotly_dark",
                )
                fig_pol.update_layout(height=400, xaxis_tickangle=-45)
                st.plotly_chart(fig_pol, use_container_width=True)

                # Gráfico ROI
                fig_roi = px.bar(
                    df_pol,
                    x="Política",
                    y="ROI Cupom (%)",
                    color="ROI Cupom (%)",
                    color_continuous_scale="RdYlGn",
                    title="ROI do Cupom (%)",
                    template="plotly_dark",
                )
                fig_roi.update_layout(height=400, xaxis_tickangle=-45)
                st.plotly_chart(fig_roi, use_container_width=True)

            # Decisão
            st.markdown("---")
            st.error(f"**Decisão Final:** {fase5.get('decisao', '—')}")

        # Desenho A/B
        st.markdown("---")
        st.markdown("### Desenho de Teste A/B (Power Analysis)")

        df_ab = obter_desenho_ab(fase5)
        if not df_ab.empty:
            st.dataframe(
                df_ab.style.format({
                    "Taxa Base (p0)": "{:.4f}%",
                    "Uplift Relativo (%)": "{:.2f}%",
                    "Clientes / Braço": "{:,.0f}",
                    "Total Clientes": "{:,.0f}",
                }),
                use_container_width=True,
                hide_index=True,
            )
            st.caption(
                "Alpha = 0.05 (bilateral), Poder = 0.80. "
                "Delta em pontos percentuais absolutos sobre p0 = 1.1831% (180d)."
            )

        # Simulador Interativo
        st.markdown("---")
        st.markdown("### Simulador Interativo de Política (Exemplo)")

        col_sim1, col_sim2, col_sim3 = st.columns(3)
        with col_sim1:
            prob_natural = st.slider(
                "Probabilidade natural de recompra (p0)", 0.0, 0.1, 0.0118, 0.001,
                format="%.4f",
                help="Taxa base observada no período (1.18% para 180d)"
            )
        with col_sim2:
            delta = st.slider(
                "Incremento hipotético da ação (delta)", 0.0, 0.05, 0.005, 0.001,
                format="%.3f",
                help="Premissa de simulação, NÃO efeito causal estimado"
            )
        with col_sim3:
            clv = st.number_input(
                "Valor futuro esperado (CLV, R$)", min_value=0.0, value=159.23, step=10.0,
                help="Ticket médio observado no treino"
            )

        col_sim4, col_sim5 = st.columns(2)
        with col_sim4:
            contribuicao = st.number_input(
                "Contribuição esperada por recompra (R$)", min_value=0.0, value=31.85, step=5.0,
                help="Margem (20%) × Ticket médio"
            )
        with col_sim5:
            custo = st.number_input(
                "Custo do incentivo (R$)", min_value=0.0, value=20.0, step=1.0,
                help="Valor do cupom/desconto"
            )

        mecanismo_label = st.selectbox(
            "Mecanismo de custo",
            ["Custo por emissão", "Desconto por resgate"],
            help="Emissão: custo incorrido ao ofertar. Resgate: custo só se cliente resgatar."
        )
        mecanismo = "emissao" if mecanismo_label == "Custo por emissão" else "resgate"

        taxa_resgate = 1.0
        if mecanismo == "resgate":
            taxa_resgate = st.slider(
                "Taxa de resgate condicional à recompra",
                0.0, 1.0, 1.0, 0.05,
                help="Fração de recompradores que efetivamente resgatam o cupom"
            )

        experiencia_ruim = st.checkbox("Primeira experiência foi ruim (entrega atrasada, avaria, etc.)")

        try:
            decisao = classificar_cliente(
                probabilidade_natural=prob_natural,
                delta_assumido=delta,
                clv_esperado=clv,
                contribuicao_por_recompra=contribuicao,
                custo_incentivo=custo,
                experiencia_ruim=experiencia_ruim,
                mecanismo=mecanismo,
                taxa_resgate_condicional=taxa_resgate,
                limiar_volta_sozinho=0.75,
            )
            st.success(f"**Segmento:** {decisao.segmento}")
            st.write(f"**Ação recomendada:** {decisao.acao}")
            col_d1, col_d2, col_d3 = st.columns(3)
            col_d1.metric("Ganho Esperado", f"R$ {decisao.ganho_esperado:,.2f}")
            col_d2.metric("Custo Esperado", f"R$ {decisao.custo_esperado:,.2f}")
            col_d3.metric("Exposição Máxima", f"R$ {decisao.exposicao_maxima:,.2f}")
            st.caption(f"Teto de incentivo pela premissa: R$ {decisao.teto_incentivo:,.2f}")
        except ValueError as erro:
            st.error(str(erro))

        st.caption(
            "⚠️ Delta é premissa de simulação, não efeito causal. "
            "Prova viria de teste A/B com grupo controle. "
            "Valor futuro não é lucro; contribuição é premissa econômica separada."
        )

# ============================================================
# ABA 5: CAMADA SQL DUCKDB
# ============================================================
with aba_sql:
    st.markdown("## Camada SQL DuckDB — Consultas Agregadas")

    if not sql_dados or "consultas" not in sql_dados:
        st.warning("Dados SQL não carregados. Execute `scripts/executar_sql.py` localmente.")
    else:
        consultas = sql_dados["consultas"]

        for nome_sql, resultado in consultas.items():
            with st.expander(f"📄 {nome_sql}.sql"):
                if isinstance(resultado, dict) and "erro" in resultado:
                    st.error(f"Erro ao executar: {resultado['erro']}")
                elif isinstance(resultado, list) and len(resultado) > 0:
                    df = pd.DataFrame(resultado)
                    st.markdown(f"**Linhas:** {len(df):,} | **Colunas:** {len(df.columns)}")
                    st.dataframe(df, use_container_width=True, hide_index=True)
                else:
                    st.caption("Resultado vazio ou não tabular.")
                    if isinstance(resultado, dict):
                        st.json(resultado)

        # Resumo do manifesto se disponível
        if "fase6_sql" in sql_dados:
            with st.expander("📋 Resumo Fase 6 SQL (do manifesto)"):
                st.json(sql_dados["fase6_sql"], expanded=False)

# Rodapé
st.markdown("---")
st.caption(
    "FicaMais v0.2 — Portfolio de Ciência de Dados (Pedro). "
    "Dados: Olist Brazilian E-commerce (público). "
    "Validação temporal point-in-time. Baseline pode vencer modelo. "
    "Sem alegação causal sem randomização. "
    "Artefatos agregados em `artifacts/`. Dados brutos em `data/raw/` (ignorado no Git)."
)
