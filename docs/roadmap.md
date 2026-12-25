# Roadmap

O detalhamento, os artefatos e a auditoria estão em `manual-execucao.md`. Este arquivo é só a ordem de execução.

## MVP público

### Fase 0 — Fonte, contrato e qualidade

Baixar a base, validar arquivos/colunas, registrar hashes e licença, reconciliar contagens e medir recompra.

**Aceite:** relatório de qualidade reproduzível e decisões de limpeza registradas.

### Fase 1 — Preparação, coortes e baselines

Agregar itens/pagamentos sem multiplicar receita, montar cortes mensais, censura, RFM, Kaplan-Meier e baselines simples.

**Aceite:** tabela de recompra por coorte com denominador, maturidade e censurados explícitos.

### Fase 2 — Recompra calibrada

Regressão logística e um modelo não linear contra baselines, com calibração temporal, PR-AUC, Brier e utilidade no orçamento.

**Aceite:** ganho confiável ou baseline publicado com rejeição documentada do modelo complexo.

### Fase 3 — Valor futuro

Frequência prevista × ticket com shrinkage, erro em holdout e sensibilidade econômica.

**Aceite:** realizado, previsão e baseline reconciliáveis; faturamento separado de contribuição.

### Fase 4 — Recomendação de categoria

Popularidade, mesma categoria, popularidade regional e afinidade, com NDCG@K, Recall@K, cobertura e cold start.

**Aceite:** recomendação explicável com fallback e comparação explícita com baseline.

### Fase 5 — Política e A/B

Simulador emissão/resgate, orçamento esperado/garantido, sensibilidade e desenho experimental dimensionado para recompra e contribuição.

**Aceite:** nenhuma premissa causal escondida e orçamento respeitado nos testes.

### Fase 6 — Produto e comunicação

Dashboard público em cinco páginas, relatório, cards de modelos, roteiro de entrevista e post somente após revisão.

**Aceite:** reprodução em ambiente limpo, CI verde e páginas revisadas, incluindo estados vazios.

## Módulos condicionais

Entram depois do MVP ou em paralelo com timebox, sem bloquear publicação:

- BG/NBD e MBG/NBD;
- Gamma-Gamma;
- Cox/hazard;
- recomendação de produto/vendedor;
- NLP de reviews;
- DuckDB, apenas se pandas virar gargalo real.

Cada módulo precisa de critério de entrada, prazo máximo de tentativa e critério de rejeição. Modelo rejeitado com evidência também é resultado.
