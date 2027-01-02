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

# Tokens de design alinhados com a landing page
st.markdown(
    """
<style>
:root {
    /* Cores - Dark first, alinhado com landing */
    --bg: #0a0a0a;
    --bg-elevated: #111111;
    --bg-card: #161616;
    --border: #262626;
    --border-strong: #333333;
    --fg: #fafafa;
    --fg-muted: #a3a3a3;
    --fg-subtle: #737373;
    --accent: #d94a2b;
    --accent-hover: #b83e24;
    --accent-soft: rgba(217, 74, 43, 0.12);
    --ok: #16a34a;
    --warn: #f59e0b;
    --danger: #ef4444;

    /* Tipografia */
    --font-display: 'Space Grotesk', system-ui, sans-serif;
    --font-ui: 'Inter', system-ui, sans-serif;
    --font-mono: 'JetBrains Mono', 'Fira Code', monospace;

    /* Escala de tipos (clamp fluida) */
    --tam-2xs: clamp(0.70rem, 0.68rem + 0.10vw, 0.75rem);
    --tam-xs: clamp(0.78rem, 0.75rem + 0.15vw, 0.875rem);
    --tam-sm: clamp(0.875rem, 0.83rem + 0.22vw, 1.00rem);
    --tam-base: clamp(0.95rem, 0.89rem + 0.30vw, 1.125rem);
    --tam-lg: clamp(1.10rem, 1.00rem + 0.50vw, 1.375rem);
    --tam-xl: clamp(1.35rem, 1.15rem + 1.00vw, 2.00rem);
    --tam-2xl: clamp(1.75rem, 1.35rem + 2.00vw, 3.25rem);
    --tam-3xl: clamp(2.25rem, 1.60rem + 3.25vw, 4.50rem);

    /* Espaçamento - grade 4px */
    --esp-1: 4px;
    --esp-2: 8px;
    --esp-3: 12px;
    --esp-4: 16px;
    --esp-5: 20px;
    --esp-6: 24px;
    --esp-8: 32px;
    --esp-10: 40px;
    --esp-12: 48px;
    --esp-16: 64px;
    --esp-20: 80px;

    /* Raio aninhado */
    --raio-sm: 8px;
    --raio-md: 12px;
    --raio-lg: 16px;
    --raio-xl: 20px;
    --raio-2xl: 28px;

    /* Transições */
    --trans-rapida: 120ms ease-out;
    --trans-padrao: 200ms ease-out;
    --trans-lenta: 350ms ease-out;
}

/* Tema claro - opcional via prefers-color-scheme */
@media (prefers-color-scheme: light) {
    :root {
        --bg: #fafafa;
        --bg-elevated: #ffffff;
        --bg-card: #f5f5f5;
        --border: #e5e5e5;
        --border-strong: #d4d4d4;
        --fg: #171717;
        --fg-muted: #525252;
        --fg-subtle: #737373;
        --accent: #d94a2b;
        --accent-hover: #b83e24;
        --accent-soft: rgba(217, 74, 43, 0.12);
    }
}

/* Grade pontilhada sutil */
.stApp::before {
    content: "";
    position: fixed;
    inset: 0;
    background-image: radial-gradient(circle, var(--border) 1px, transparent 1px);
    background-size: 40px 40px;
    opacity: 0.03;
    pointer-events: none;
    z-index: 0;
}

/* Reset base Streamlit */
.stApp {
    background-color: var(--bg);
    color: var(--fg);
    font-family: var(--font-ui);
    font-size: var(--tam-base);
    line-height: 1.6;
    -webkit-font-smoothing: antialiased;
    -moz-osx-font-smoothing: grayscale;
}

/* Tipografia */
h1, h2, h3, h4, h5, h6 {
    font-family: var(--font-display);
    font-weight: 600;
    line-height: 1.15;
    color: var(--fg);
    letter-spacing: -0.02em;
}

h1 { font-size: var(--tam-3xl); }
h2 { font-size: var(--tam-2xl); }
h3 { font-size: var(--tam-xl); }
h4 { font-size: var(--tam-lg); }

p, li, span, div { font-family: var(--font-ui); }

/* Números em mono */
[data-testid="stMetricValue"],
[data-testid="stMetricDelta"],
.stDataFrame code,
code,
kbd,
pre,
.samp {
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: var(--bg-elevated);
    border-right: 1px solid var(--border);
    padding: var(--esp-6) var(--esp-4);
}

section[data-testid="stSidebar"] .stMarkdown h1,
section[data-testid="stSidebar"] .stMarkdown h2,
section[data-testid="stSidebar"] .stMarkdown h3 {
    font-family: var(--font-display);
}

section[data-testid="stSidebar"] .stMarkdown hr {
    border-color: var(--border);
    margin: var(--esp-6) 0;
}

/* Métricas */
[data-testid="stMetric"] {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--raio-lg);
    padding: var(--esp-5) var(--esp-6);
    transition: border-color var(--trans-padrao), box-shadow var(--trans-padrao);
}

[data-testid="stMetric"]:hover {
    border-color: var(--border-strong);
    box-shadow: 0 4px 24px rgba(0,0,0,0.3);
}

[data-testid="stMetricLabel"] {
    font-family: var(--font-ui);
    font-size: var(--tam-sm);
    color: var(--fg-muted);
    font-weight: 400;
}

[data-testid="stMetricValue"] {
    font-family: var(--font-mono);
    font-size: var(--tam-2xl);
    font-weight: 500;
    color: var(--fg);
}

[data-testid="stMetricDelta"] {
    font-family: var(--font-mono);
    font-size: var(--tam-sm);
}

/* Botões */
.stButton > button {
    background: var(--accent);
    color: #fff;
    border: none;
    border-radius: var(--raio-md);
    font-family: var(--font-ui);
    font-size: var(--tam-sm);
    font-weight: 500;
    padding: var(--esp-3) var(--esp-5);
    transition: background-color var(--trans-rapida), transform var(--trans-rapida);
}

.stButton > button:hover {
    background: var(--accent-hover);
    transform: translateY(-1px);
}

.stButton > button:active {
    transform: translateY(0);
}

.stButton > button:focus-visible {
    outline: 2px solid var(--accent);
    outline-offset: 2px;
}

.stDownloadButton > button {
    background: var(--accent);
    color: #fff;
    border: none;
    border-radius: var(--raio-md);
    font-family: var(--font-ui);
    font-size: var(--tam-sm);
    font-weight: 500;
    padding: var(--esp-3) var(--esp-5);
}

.stDownloadButton > button:hover {
    background: var(--accent-hover);
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: var(--esp-2);
    background: transparent;
    border-bottom: 1px solid var(--border);
    padding-bottom: 0;
}

.stTabs [data-baseweb="tab"] {
    background: transparent;
    border: none;
    border-radius: var(--raio-sm) var(--raio-sm) 0 0;
    color: var(--fg-muted);
    font-family: var(--font-ui);
    font-size: var(--tam-sm);
    font-weight: 500;
    padding: var(--esp-3) var(--esp-4);
    transition: color var(--trans-rapida);
}

.stTabs [data-baseweb="tab"]:hover {
    color: var(--fg);
}

.stTabs [aria-selected="true"] {
    color: var(--accent) !important;
    background: var(--accent-soft);
}

.stTabs [aria-selected="true"]::after {
    content: "";
    position: absolute;
    bottom: -1px;
    left: 0;
    right: 0;
    height: 2px;
    background: var(--accent);
    border-radius: 2px 2px 0 0;
}

/* Expander */
div[data-testid="stExpander"] details {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--raio-lg);
    overflow: hidden;
}

div[data-testid="stExpander"] summary {
    font-family: var(--font-ui);
    font-size: var(--tam-base);
    font-weight: 500;
    padding: var(--esp-4) var(--esp-5);
    color: var(--fg);
}

div[data-testid="stExpander"] summary:hover {
    background: var(--bg-elevated);
}

/* DataFrame */
.stDataFrame {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--raio-lg);
    overflow: hidden;
}

.stDataFrame [data-testid="stTable"] {
    font-family: var(--font-ui);
    font-size: var(--tam-sm);
}

.stDataFrame th {
    background: var(--bg-elevated);
    color: var(--fg-subtle);
    font-family: var(--font-ui);
    font-size: var(--tam-xs);
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    border-bottom: 1px solid var(--border);
    padding: var(--esp-3) var(--esp-4);
}

.stDataFrame td {
    border-bottom: 1px solid var(--border);
    padding: var(--esp-2) var(--esp-4);
    color: var(--fg);
}

.stDataFrame tr:last-child td {
    border-bottom: none;
}

.stDataFrame tr:hover td {
    background: var(--bg-elevated);
}

/* Inputs */
.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"],
.stSlider,
.stMultiSelect div[data-baseweb="select"] {
    font-family: var(--font-ui) !important;
    font-size: var(--tam-sm) !important;
}

.stTextInput input,
.stNumberInput input {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--raio-md) !important;
    color: var(--fg) !important;
    padding: var(--esp-2) var(--esp-4) !important;
}

.stTextInput input:focus,
.stNumberInput input:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px var(--accent-soft) !important;
}

.stSelectbox div[data-baseweb="select"] > div {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--raio-md) !important;
    color: var(--fg) !important;
}

.stSlider [data-testid="stThumbValue"] {
    background: var(--accent) !important;
    color: #fff !important;
    font-family: var(--font-mono) !important;
    font-size: var(--tam-xs) !important;
    border-radius: var(--raio-sm) !important;
    padding: 2px 6px !important;
}

.stSlider [role="slider"] {
    background: var(--accent) !important;
}

.stCheckbox label {
    font-family: var(--font-ui) !important;
    font-size: var(--tam-sm) !important;
    color: var(--fg) !important;
}

/* Alert/Info/Warning/Error */
.stAlert {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--raio-lg) !important;
    padding: var(--esp-4) var(--esp-5) !important;
    color: var(--fg) !important;
}

.stInfo {
    border-left: 3px solid var(--accent) !important;
}

.stSuccess {
    border-left: 3px solid var(--ok) !important;
}

.stWarning {
    border-left: 3px solid var(--warn) !important;
}

.stError {
    border-left: 3px solid var(--danger) !important;
}

/* Caption / small text */
.stCaption, .stMarkdown small, caption {
    font-family: var(--font-ui);
    font-size: var(--tam-xs);
    color: var(--fg-subtle);
    line-height: 1.5;
}

/* Horizontal rule */
hr {
    border: none;
    border-top: 1px solid var(--border);
    margin: var(--esp-8) 0;
}

/* Plotly charts container */
.stPlotlyChart {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--raio-lg);
    padding: var(--esp-4);
    margin: var(--esp-4) 0;
}

/* Scrollbar */
::-webkit-scrollbar {
    width: 8px;
    height: 8px;
}
::-webkit-scrollbar-track {
    background: var(--bg);
}
::-webkit-scrollbar-thumb {
    background: var(--border-strong);
    border-radius: 4px;
}
::-webkit-scrollbar-thumb:hover {
    background: var(--fg-subtle);
}

/* Respeita prefers-reduced-motion */
@media (prefers-reduced-motion: reduce) {
    *,
    *::before,
    *::after {
        animation-duration: 0.01ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: 0.01ms !important;
        scroll-behavior: auto !important;
    }
}

/* Badges estilo pílula para vereditos */
.badge {
    display: inline-flex;
    align-items: center;
    padding: 2px var(--esp-3);
    border-radius: 999px;
    font-family: var(--font-ui);
    font-size: var(--tam-xs);
    font-weight: 500;
    line-height: 1;
    white-space: nowrap;
}

.badge-adotado {
    background: rgba(22, 163, 74, 0.15);
    color: #22c55e;
    border: 1px solid rgba(22, 163, 74, 0.3);
}

.badge-baseline {
    background: rgba(245, 158, 11, 0.15);
    color: #fbbf24;
    border: 1px solid rgba(245, 158, 11, 0.3);
}

.badge-rejeitado {
    background: rgba(239, 68, 68, 0.15);
    color: #f87171;
    border: 1px solid rgba(239, 68, 68, 0.3);
}

/* Animação de entrada suave para elementos */
@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(12px); }
    to { opacity: 1; transform: translateY(0); }
}

.reveal {
    animation: fadeInUp var(--trans-lenta) ease-out both;
}

.reveal-delay-1 { animation-delay: 80ms; }
.reveal-delay-2 { animation-delay: 160ms; }
.reveal-delay-3 { animation-delay: 240ms; }
.reveal-delay-4 { animation-delay: 320ms; }

@media (prefers-reduced-motion: reduce) {
    .reveal {
        animation: none !important;
        opacity: 1 !important;
        transform: none !important;
    }
}
</style>
""",
    unsafe_allow_html=True,
)

# Carregamento de fontes via preconnect
st.markdown(
    """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet>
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
    st.markdown(
        '<h1 style="font-family: var(--font-display); font-size: var(--tam-xl); margin-bottom: var(--esp-2);">↩ FicaMais</h1>',
        unsafe_allow_html=True,
    )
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
        if k == "Fase 6":
            st.markdown(f'<span class="badge badge-adotado">{k}</span> — {v}', unsafe_allow_html=True)
        elif k in ["Fase 0", "Fase 1", "Fase 2", "Fase 3", "Fase 4", "Fase 5"]:
            st.markdown(f'{k} — {v} ✅')
        else:
            st.markdown(f'{k} — {v} ⏳')

    st.markdown("---")
    st.caption("**Dados:** Olist Brazilian E-commerce (público)")
    st.caption("**Validação:** Temporal, point-in-time")
    st.caption("**Sem alegação causal sem randomização**")

# Título principal
st.markdown(
    '<h1 class="reveal">↩ FicaMais</h1>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p class="reveal reveal-delay-1" style="font-size: var(--tam-lg); color: var(--fg-muted); max-width: 70ch;">Retenção, Recompra, Valor Futuro e Políticas de Incentivo no E-commerce Brasileiro</p>',
    unsafe_allow_html=True,
)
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
    st.markdown('<h2 class="reveal">Visão Geral do Projeto</h2>', unsafe_allow_html=True)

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
    st.markdown('<h3 class="reveal reveal-delay-1">Decisões Principais por Fase</h3>', unsafe_allow_html=True)

    decisoes = [
        ("Fase 1", "Coortes mensais com censura explícita; Baselines RFM/Frequência/Recência; Kaplan-Meier puro"),
        ("Fase 2 (90d)", '<span class="badge badge-adotado">Adotado</span> Modelo logístico calibrado supera baseline frequência'),
        ("Fase 2 (180d)", '<span class="badge badge-baseline">Baseline venceu</span> Modelo rejeitado — Baseline RFM venceu'),
        ("Fase 3", "Modelo duas-partes (P(recompra) × E[valor|recompra]) vs Regressão direta; Baselines transparentes"),
        ("Fase 4", "Baseline repetição vence candidatos (Markov, SVD, Item-Item) — NDCG@10 e Recall@10"),
        ("Fase 5", "10 políticas simuladas; <span class=\"badge badge-rejeitado\">Nenhuma aprovada</span> sem teste A/B; Segmentar por valor esperado domina aleatória"),
    ]

    for i, (fase, desc) in enumerate(decisoes):
        st.markdown(f'<p class="reveal reveal-delay-{min(i+2, 4)}"><strong>{fase}:</strong> {desc}</p>', unsafe_allow_html=True)

    # Métricas chave
    st.markdown('<h3 class="reveal reveal-delay-1">Métricas-Chave (Auditadas)</h3>', unsafe_allow_html=True)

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
    st.markdown('<h2 class="reveal">Recompra & Kaplan-Meier (Fase 1)</h2>', unsafe_allow_html=True)

    if not fase1 or "baselines_por_horizonte" not in fase1:
        st.warning("Dados da Fase 1 não carregados.")
    else:
        # Kaplan-Meier Curve
        st.markdown('<h3 class="reveal reveal-delay-1">Curva de Kaplan-Meier — Sobrevivência até Recompra</h3>', unsafe_allow_html=True)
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
                line={"color": "#d94a2b", "width": 3},
                marker={"size": 6, "color": "#d94a2b"},
            ))
            fig_km.add_trace(go.Scatter(
                x=df_km["Tempo (dias)"],
                y=df_km["CI S(t) Sup"],
                mode="lines",
                name="IC 95% Sup",
                line={"color": "#d94a2b", "width": 1, "dash": "dot"},
                showlegend=False,
            ))
            fig_km.add_trace(go.Scatter(
                x=df_km["Tempo (dias)"],
                y=df_km["CI S(t) Inf"],
                mode="lines",
                name="IC 95% Inf",
                fill="tonexty",
                fillcolor="rgba(217, 74, 43, 0.1)",
                line={"color": "#d94a2b", "width": 1, "dash": "dot"},
                showlegend=False,
            ))
            fig_km.update_layout(
                template="plotly_dark",
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font={"family": "Inter, system-ui, sans-serif", "color": "#fafafa"},
                xaxis_title="Dias desde primeira compra",
                yaxis_title="Probabilidade de Sobrevivência",
                yaxis={"range": [0.95, 1.0], "gridcolor": "rgba(255,255,255,0.05)"},
                xaxis={"gridcolor": "rgba(255,255,255,0.05)"},
                height=400,
                legend={"orientation": "h", "y": 1.02, "x": 0},
                margin={"l": 60, "r": 20, "t": 20, "b": 50},
            )
            st.plotly_chart(fig_km, use_container_width=True)

            st.caption(
                f"Clientes: {fase1['kaplan_meier']['clientes']:,} | "
                f"Eventos: {fase1['kaplan_meier']['eventos']:,} | "
                f"Censurados: {fase1['kaplan_meier']['censurados']:,}"
            )

        st.markdown("---")

        # Baselines por horizonte
        st.markdown('<h3 class="reveal reveal-delay-1">Taxas de Recompra por Horizonte (Baselines Fase 1)</h3>', unsafe_allow_html=True)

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
    st.markdown('<h2 class="reveal">Valor Futuro Esperado (Fase 3) & Recomendação de Categoria (Fase 4)</h2>', unsafe_allow_html=True)

    # --- FASE 3 ---
    st.markdown('<h3 class="reveal reveal-delay-1">Fase 3 — Valor Futuro Esperado (CLV)</h3>', unsafe_allow_html=True)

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
                    decisao_texto = adocao.get('decisao', '—')
                    if "adotado" in decisao_texto.lower():
                        badge_class = "badge-adotado"
                    elif "baseline" in decisao_texto.lower():
                        badge_class = "badge-baseline"
                    else:
                        badge_class = "badge-rejeitado"
                    st.markdown(f"**Decisão de Adoção:** <span class=\"badge {badge_class}\">{decisao_texto}</span>", unsafe_allow_html=True)
                    if "motivo" in adocao:
                        st.caption(f"Motivo: {adocao['motivo']}")

                # Calibração decis
                if "calibracao_decis" in res:
                    cal_dec = res["calibracao_decis"]
                    st.markdown("**Calibração por Decis (Teste Final):**")
                    df_cal = pd.DataFrame(cal_dec)
                    if not df_cal.empty:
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
    st.markdown('<h3 class="reveal reveal-delay-1">Fase 4 — Recomendação de Categoria (Horizonte 180d)</h3>', unsafe_allow_html=True)

    if not fase4 or "folds" not in fase4:
        st.warning("Dados da Fase 4 não carregados.")
    else:
        # Decisão final
        if "decisao" in fase4:
            decisao = fase4["decisao"]
            if "baseline" in decisao.lower():
                badge_class = "badge-baseline"
            elif "adotado" in decisao.lower():
                badge_class = "badge-adotado"
            else:
                badge_class = "badge-rejeitado"
            st.markdown(f"**Decisão:** <span class=\"badge {badge_class}\">{decisao}</span>", unsafe_allow_html=True)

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
                    text="Método",
                    color="COBERTURA_TOP10",
                    size="NOVIDADE_MEDIA",
                    title="Recall@10 vs NDCG@10 (tamanho = Novidade, cor = Cobertura Top-10)",
                    template="plotly_dark",
                    color_continuous_scale=[[0, "#525252"], [1, "#d94a2b"]],
                )
                fig_rec.update_traces(textposition="top center", marker={"line": {"width": 1, "color": "#fff"}})
                fig_rec.update_layout(
                    height=400,
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    font={"family": "Inter, system-ui, sans-serif", "color": "#fafafa"},
                    xaxis={"gridcolor": "rgba(255,255,255,0.05)"},
                    yaxis={"gridcolor": "rgba(255,255,255,0.05)"},
                    margin={"l": 60, "r": 20, "t": 50, "b": 50},
                )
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
    st.markdown('<h2 class="reveal">Políticas de Incentivo — Simulação Fase 5</h2>', unsafe_allow_html=True)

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
            st.markdown('<h3 class="reveal reveal-delay-1">Cenário Central</h3>', unsafe_allow_html=True)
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
            st.markdown('<h3 class="reveal reveal-delay-1">10 Políticas Avaliadas</h3>', unsafe_allow_html=True)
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
                    color_continuous_scale=[[0, "#ef4444"], [0.5, "#f59e0b"], [1, "#16a34a"]],
                    title="Lucro Incremental Esperado por Cliente Ofertado",
                    template="plotly_dark",
                )
                fig_pol.update_layout(
                    height=400,
                    xaxis_tickangle=-45,
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    font={"family": "Inter, system-ui, sans-serif", "color": "#fafafa"},
                    xaxis={"gridcolor": "rgba(255,255,255,0.05)"},
                    yaxis={"gridcolor": "rgba(255,255,255,0.05)"},
                    margin={"l": 60, "r": 20, "t": 50, "b": 80},
                )
                st.plotly_chart(fig_pol, use_container_width=True)

                # Gráfico ROI
                fig_roi = px.bar(
                    df_pol,
                    x="Política",
                    y="ROI Cupom (%)",
                    color="ROI Cupom (%)",
                    color_continuous_scale=[[0, "#ef4444"], [0.5, "#f59e0b"], [1, "#16a34a"]],
                    title="ROI do Cupom (%)",
                    template="plotly_dark",
                )
                fig_roi.update_layout(
                    height=400,
                    xaxis_tickangle=-45,
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    font={"family": "Inter, system-ui, sans-serif", "color": "#fafafa"},
                    xaxis={"gridcolor": "rgba(255,255,255,0.05)"},
                    yaxis={"gridcolor": "rgba(255,255,255,0.05)"},
                    margin={"l": 60, "r": 20, "t": 50, "b": 80},
                )
                st.plotly_chart(fig_roi, use_container_width=True)

            # Decisão
            st.markdown("---")
            st.markdown(f"**Decisão Final:** <span class=\"badge badge-rejeitado\">{fase5.get('decisao', '—')}</span>", unsafe_allow_html=True)

        # Desenho A/B
        st.markdown("---")
        st.markdown('<h3 class="reveal reveal-delay-1">Desenho de Teste A/B (Power Analysis)</h3>', unsafe_allow_html=True)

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
        st.markdown('<h3 class="reveal reveal-delay-1">Simulador Interativo de Política (Exemplo)</h3>', unsafe_allow_html=True)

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
            segmento_badge = "badge-adotado" if "ofertar" in decisao.acao.lower() else "badge-rejeitado"
            st.markdown(f"**Segmento:** <span class=\"badge {segmento_badge}\">{decisao.segmento}</span>", unsafe_allow_html=True)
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
    st.markdown('<h2 class="reveal">Camada SQL DuckDB — Consultas Agregadas</h2>', unsafe_allow_html=True)

    if not sql_dados or "consultas" not in sql_dados:
        st.warning("Dados SQL não carregados. Execute `scripts/executar_sql.py` localmente.")
    else:
        consultas = sql_dados["consultas"]

        for i, (nome_sql, resultado) in enumerate(consultas.items()):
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