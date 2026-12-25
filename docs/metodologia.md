# Metodologia

O manual completo está em `manual-execucao.md`. Este resumo guarda as decisões que não podem ser esquecidas durante a implementação.

## Pergunta

Dado o histórico de um cliente até uma data de corte, qual é a probabilidade de ele comprar de novo, quando, quanto tende a gastar, o que recomendar e vale a pena gastar incentivo?

## Regras não negociáveis

1. Features usam apenas informação disponível antes da data de corte.
2. Review entra na data de criação; entrega/atraso realizado entra depois da entrega.
3. Cliente sem janela completa é censurado, não churn automático.
4. Horizonte de treino não invade validação ou teste.
5. `customer_unique_id` é a pessoa; `customer_id` é por pedido.
6. Itens e pagamentos são agregados antes dos joins para não multiplicar receita.
7. Mercadoria, frete, pagamento, faturamento e contribuição são conceitos separados.
8. Todo modelo é comparado a baseline declarado; baseline pode vencer.
9. Probabilidade exige calibração; ranking exige NDCG/Recall e cobertura.
10. Valor futuro exige erro em holdout temporal e premissas explícitas.
11. Incentivo exige `p0`, `delta`, mecanismo de custo, orçamento e sensibilidade.
12. Sem randomização, não se afirma uplift causal.

## Decisões de população e alvo

- Janela principal planejada: janeiro/2017 a agosto/2018, com sensibilidade para a janela completa.
- Histórico anterior à janela principal é preservado quando disponível.
- Coorte incidente e cliente prevalente com histórico truncado são separados.
- Alvo principal: compra registrada e não cancelada/indisponível em `[corte, corte + horizonte)`.
- Sensibilidade: compra entregue, com janela de confirmação explícita.
- Compras no mesmo dia seguem convenções separadas para métrica comercial e modelos temporais.

## Camadas do MVP

### Coortes e baselines

Cortes mensais, desfechos de 90/180 dias, censura, RFM, taxa por segmento e Kaplan-Meier com população em risco.

### Recompra

Regressão logística primeiro, modelo não linear depois. Calibração temporal, PR-AUC, Brier, lift, precisão no orçamento e incerteza por cliente/corte.

### Valor futuro

Frequência prevista × ticket com shrinkage. Gamma-Gamma é condicional e exige checar frequência, ticket e população elegível.

### Recomendação

Categoria primeiro. Popularidade, mesma categoria e popularidade regional são baselines obrigatórios antes de afinidade/coocorrência. Produto, vendedor e NLP são condicionais.

### Política e experimento

Simulação com probabilidade natural, delta hipotético, contribuição, custo por emissão/resgate, custo esperado e exposição máxima. Teste A/B randomizado por cliente, dimensionado para recompra e contribuição, com guardrails.

## Módulos condicionais

BG/NBD, MBG/NBD, Gamma-Gamma, Cox/hazard, produto/vendedor e NLP só entram com suporte, compatibilidade, timebox e critério de rejeição. Atividade latente nunca é apresentada como probabilidade direta de recompra.
