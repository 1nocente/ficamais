import streamlit as st

from ficamais.politica import classificar_cliente

st.set_page_config(page_title="FicaMais", page_icon="↩", layout="wide")

st.title("FicaMais")
st.subheader("Quem volta, quanto vale e o que oferecer no e-commerce brasileiro")
st.info(
    "Scaffold v0.2: manual de execução mesclado e decisão econômica revisada. "
    "Ainda não há modelo treinado nem resultado com a base Olist. "
    "Os valores abaixo são ilustrativos."
)

st.markdown("## A decisão que a empresa precisa tomar")
colunas = st.columns(4)
segmentos = [
    ("Volta sozinha", "Recomendação sem incentivo"),
    ("Recuperável e valiosa", "Oferta direcionada com teto"),
    ("Experiência quebrou", "Recuperação de serviço"),
    ("Provavelmente foi embora", "Não gastar incentivo"),
]
for coluna, (titulo, acao) in zip(colunas, segmentos):
    with coluna:
        st.metric(titulo, acao)

st.markdown("## Simulador de política — exemplo")
probabilidade_natural = st.slider(
    "Probabilidade natural de recompra sem ação (p0)", 0.0, 1.0, 0.10, 0.01
)
delta = st.slider("Incremento hipotético da ação (delta)", 0.0, 0.30, 0.05, 0.005)
clv = st.number_input(
    "Valor futuro esperado de compras (R$)", min_value=0.0, value=180.0, step=10.0
)
contribuicao = st.number_input(
    "Contribuição esperada por recompra (R$)", min_value=0.0, value=60.0, step=5.0
)
mecanismo_label = st.selectbox(
    "Mecanismo de custo",
    ["Custo por emissão", "Desconto por resgate"],
)
mecanismo = "emissao" if mecanismo_label == "Custo por emissão" else "resgate"
custo = st.number_input("Custo/desconto do incentivo (R$)", min_value=0.0, value=10.0, step=1.0)
taxa_resgate = st.slider(
    "Taxa de resgate condicional à recompra",
    0.0,
    1.0,
    1.0,
    0.05,
    disabled=mecanismo == "emissao",
)
experiencia_ruim = st.checkbox("Primeira experiência foi ruim")

try:
    decisao = classificar_cliente(
        probabilidade_natural=probabilidade_natural,
        delta_assumido=delta,
        clv_esperado=clv,
        contribuicao_por_recompra=contribuicao,
        custo_incentivo=custo,
        experiencia_ruim=experiencia_ruim,
        mecanismo=mecanismo,
        taxa_resgate_condicional=taxa_resgate,
        limiar_volta_sozinho=0.75,
    )
except ValueError as erro:
    st.error(str(erro))
else:
    st.write(f"**Segmento:** {decisao.segmento}")
    st.write(f"**Ação recomendada:** {decisao.acao}")
    st.write(f"**Ganho esperado da ação:** R$ {decisao.ganho_esperado:,.2f}")
    st.write(f"**Custo esperado:** R$ {decisao.custo_esperado:,.2f}")
    st.write(f"**Exposição máxima:** R$ {decisao.exposicao_maxima:,.2f}")
    st.write(f"**Teto de incentivo pela premissa:** R$ {decisao.teto_incentivo:,.2f}")

st.caption(
    "Delta aqui é premissa de simulação, não efeito causal estimado. "
    "A prova viria de teste A/B com grupo de controle. "
    "Valor futuro de compras não é lucro; contribuição é premissa econômica separada."
)

with st.expander("Metodologia e limites"):
    st.markdown(
        """
        - Coortes mensais com data de corte: features só usam o passado disponível.
        - Review, entrega e atraso respeitam a data em que a informação existia.
        - Cliente sem janela completa é censurado, não rotulado como churn.
        - Itens e pagamentos são agregados antes dos joins para não duplicar receita.
        - Baseline pode vencer; modelos avançados são condicionais.
        - Recomendação com baselines, NDCG@K, Recall@K, cobertura e cold start.
        - Incentivo separa emissão de resgate, custo esperado de exposição máxima.
        - Sem campanha randomizada, não há promessa de uplift causal.
        """
    )
