# Manual de execução do FicaMais

Este manual mescla o scaffold inicial com o plano externo trazido pelo Pedro. Ele é a constituição metodológica do projeto: define o que precisa ser provado, em que ordem, e o que não pode ser afirmado sem evidência.

Não há, neste documento, resultado de modelo nem análise da base Olist. Toda métrica real permanece por medir.

## Decisões que resolvem conflitos

1. **Estrutura simples primeiro.** O repositório mantém pacote `ficamais/` na raiz, `app.py`, `scripts/`, `docs/` e `tests/`. Não refatorar para `src/` só para obedecer a um plano; evoluir quando a Fase 0/1 provar necessidade.
2. **MVP público antes do sistema completo.** Primeiro dados, coortes, baselines, um modelo calibrado, valor simples, recomendação de categoria, simulador e dashboard honesto.
3. **Módulos avançados são condicionais.** BG/NBD, MBG/NBD, Gamma-Gamma, Cox/hazard, produto/vendedor e NLP entram com critério de entrada, timebox e possibilidade de rejeição documentada.
4. **Python >=3.11.** CI testa 3.11 e 3.13. Biblioteca BTYD precisa passar por spike de compatibilidade antes de virar promessa.
5. **Pandas primeiro.** DuckDB/Parquet só entram se memória, join ou reprodutibilidade pedirem.
6. **Notebooks são exploração e relatório.** Lógica reutilizável mora no pacote e é coberta por testes.
7. **Baseline pode vencer.** Se o modelo complexo não trouxer ganho confiável, o resultado publicado é o baseline e a rejeição do modelo complexo.
8. **Storytelling continua central.** Método forte sem história vira relatório; história sem método vira marketing. O FicaMais precisa dos dois.

## Regras inegociáveis

- Nunca inventar resultado, arquivo, nome de produto, preço atual, estoque ou credencial.
- Nunca confundir faturamento com lucro, atividade latente com recompra, associação com causalidade ou simulação de cupom com uplift observado.
- Respeitar disponibilidade temporal e censura.
- Ajustar transformações, seleção de variáveis e hiperparâmetros apenas nas partições permitidas.
- Comparar cada modelo com baseline declarado.
- Não esconder a raridade de recompra; ela é parte do problema.
- Dados sintéticos só em testes ou demonstração explicitamente separada.
- Preservar licença e atribuição; não publicar base bruta nem enviar dados a serviço externo sem autorização.
- Painel não treina modelo no carregamento nem baixa base para esconder artefato ausente.

## MVP e módulos condicionais

### MVP público

1. Fase 0 — fonte, contrato e qualidade.
2. Fase 1 — coortes, censura, baselines e Kaplan-Meier.
3. Fase 2 — probabilidade de recompra calibrada contra baseline.
4. Fase 3 — valor futuro simples com shrinkage e erro em holdout.
5. Fase 4 — recomendação de categoria contra baselines.
6. Fase 5 — simulador econômico, desenho A/B e dashboard.

### Condicionais com timebox

| Módulo | Entra se | Sai/rejeita se |
|---|---|---|
| BG/NBD e MBG/NBD | houver biblioteca compatível ou implementação validável e suporte temporal | não convergir, for instável ou não melhorar frequência/calibração |
| Gamma-Gamma | valores positivos e hipótese frequência-ticket examinada | população elegível for pequena demais ou erro piorar |
| Cox/hazard | houver covariáveis disponíveis no corte e pressupostos checáveis | calibração por horizonte for ruim |
| Produto/vendedor | houver suporte e catálogo histórico suficiente | cold start dominar sem ganho sobre categoria |
| NLP de review | texto tiver cobertura e avaliação contra nota/tema | virar enfeite sem melhorar explicação ou decisão |
| DuckDB | pandas virar gargalo real | for só preferência estética |

## Fases e aceite

### Fase 0 — Ambiente, fonte e contrato

- Inspecionar diretório, preservar arquivos e registrar seed, moeda, fuso presumido e unidade temporal.
- Obter CSVs oficiais da Olist; registrar origem, licença, data de obtenção e hashes.
- Inventariar chaves, ausências, duplicatas, órfãos e datas inválidas.
- Medir recompra antes de assumir qualquer taxa.
- Comparar janela janeiro/2017-agosto/2018 com janela completa, preservando histórico anterior disponível.

**Aceite:** contagens rastreáveis, cardinalidades documentadas, licença verificada e relatório de qualidade reproduzível.

### Fase 1 — Preparação correta

- `customer_unique_id` é a pessoa; `order_id` é o pedido; validar ligação por `customer_id`.
- Agregar itens e pagamentos antes de juntar pedidos.
- Separar mercadoria, frete e pagamento; reconciliar diferenças sem somar preço e pagamento como receita.
- Definir seleção/data de reviews; texto vazio não é neutro.
- Agregar coordenadas por prefixo postal; distância é aproximada, não trajeto.
- IDs e prefixos postais são texto, preservando zeros à esquerda.

**Aceite:** joins preservam pedidos, valores reconciliam por dimensão e descartes têm motivo.

### Fase 2 — Tempo, censura e população

- Cortes mensais: história estritamente anterior ao corte; alvo em `[corte, corte + horizonte)`.
- Disponibilidade por feature: review na criação; entrega/atraso realizado só depois da entrega; promessa conhecida pode ser usada com definição própria.
- Elegibilidade histórica é separada do alvo retrospectivo.
- Alvo principal: compra registrada e não cancelada/indisponível. Sensibilidade: compra entregue, com janela de confirmação explícita.
- Rótulo 90/180 dias só com acompanhamento completo; demais são censurados.
- Compras no mesmo dia: pedidos distintos para métrica comercial; convenção própria para modelos que exigem períodos distintos.
- Separar coorte incidente de cliente prevalente com histórico truncado.
- Treino, validação e teste são temporais; horizonte do treino não invade validação.

**Aceite:** evento futuro não altera feature passada; fronteiras e censura testadas.

### Fase 3 — Coortes e baselines

- Recompra por coorte com denominador, maturidade e censura.
- RFM, taxa global, taxa por segmento e regras de recência/frequência.
- Kaplan-Meier com intervalos e população em risco. Sem atingir 50%, não reportar mediana; usar probabilidade no horizonte ou tempo restrito.

**Aceite:** tabela reproduzível de clientes, positivos, censurados e recompra, com limitações explícitas.

### Fase 4 — Recompra e sobrevivência

- Começar por regressão logística; depois comparar um modelo não linear.
- Pré-processamento ajustado só no treino.
- Calibração em validação temporal separada; poucos positivos pedem calibração simples.
- Avaliar PR-AUC/prevalência, Brier contra constante, calibração, lift e precisão no orçamento.
- Separar compra única de recorrente e reportar variação entre cortes.
- BG/NBD/MBG/NBD apenas como módulo condicional; atividade latente fica separada de probabilidade de recompra.
- Cox/hazard com pressupostos e calibração por horizonte.
- Incerteza por reamostragem de clientes, preservando snapshots do mesmo cliente.

**Aceite:** se não houver ganho confiável, publica-se o baseline.

### Fase 5 — Valor futuro

- Prever soma futura de mercadorias em 6/12 meses, com desconto e moeda configuráveis.
- Não chamar faturamento de lucro.
- Baseline: frequência prevista × ticket com shrinkage populacional/por segmento.
- Gamma-Gamma só para população elegível e hipótese examinada.
- Avaliar MAE, erro agregado e calibração por faixas. Evitar MAPE com zeros.
- Avaliar 12 meses só onde há observação completa.

**Aceite:** realizado, previsão e baseline reconciliáveis; margem hipotética nunca aparece como dado real.

### Fase 6 — Recomendação e NLP opcional

- Comparar popularidade histórica, mesma categoria e popularidade regional antes de afinidade/coocorrência/atributos.
- Candidatos usam catálogo observado antes do corte. Sem estoque histórico, disponibilidade comercial é desconhecida.
- Avaliar próxima compra após o corte separando ocorrência de recompra e qualidade do ranking entre compradores.
- Reportar Recall@K, NDCG@K, cobertura, diversidade, viés de popularidade e cold start.
- Produto/vendedor exigem suporte; mostrar IDs/atributos reais, não nomes ou preços atuais inventados.
- NLP só com análise de erro; nota é rótulo aproximado.

**Aceite:** toda sugestão tem motivo, fallback e comparação com baseline.

### Fase 7 — Incentivo e experimento

- Separar probabilidade natural `p0` de incremento hipotético `delta`.
- Exigir `p1 = p0 + delta` entre zero e um.
- Diferenciar custo por emissão e custo por resgate.
- Incluir desconto dado a quem voltaria sozinho no custo esperado de resgate.
- Comparar não oferecer, selecionar por probabilidade, por valor e por ganho esperado.
- Orçamento precisa dizer se limita custo esperado ou exposição máxima garantida.
- Desenhar A/B randomizado por cliente, com estratificação e intenção de tratar.
- Métrica primária: contribuição incremental por cliente elegível. Dimensionar por recompra e por simulação/bootstrap da contribuição.
- Guardrails: descadastro, reclamação, abuso de cupom, devolução quando houver dado e margem negativa.

**Aceite:** orçamento respeitado, delta zero não gera ganho positivo após custo e nenhuma premissa causal fica escondida.

### Fase 8 — Produto e reprodução

Cinco páginas Streamlit: Cliente, Coortes, Incentivos, Recomendações e Metodologia.

- Mostrar corte, horizonte, população, premissas e qualidade.
- Identificar dado histórico e cenário hipotético.
- Expor só agregados e exemplos pseudonimizados; sem base bruta, texto integral de review ou localização precisa.
- Painel lê artefatos e manifesto; não treina nem baixa base.
- Testar filtros vazios, artefatos ausentes e alteração de orçamento.
- Entregar README, cards de modelos, relatório executivo e roteiro de entrevista.
- LinkedIn só após revisão e aprovação.

**Aceite:** reprodução em ambiente limpo, CI verde, cinco páginas revisadas e conclusões sustentadas.

## Artefatos mínimos

- `orders_fact`: uma linha por pedido, sem duplicar receita.
- `customer_snapshot`: cliente + corte, só com informação disponível no corte.
- `customer_outcome`: cliente + corte + horizonte, com maturidade e censura.
- `prediction_artifact`: probabilidade, frequência, valor, modelo/versão e fallback.
- `recommendation_artifact`: candidato, posição, score, motivo, baseline e fallback.
- `evaluation_artifact`: população, positivos, métrica, baseline, intervalo e convenção.
- `run_manifest`: hashes, versões, seed, parâmetros, janelas, caminhos e status dos testes, sem segredos.

## Avaliação pré-especificada

Antes de comparar modelos, fixar população, horizonte, corte, métricas e baselines. Não escolher métrica depois de ver qual modelo ganha.

- Recompra: PR-AUC, Brier, calibração e utilidade no orçamento.
- Sobrevivência: curva, população em risco, censura, discriminação e calibração por horizonte.
- Frequência futura: previsto versus realizado por recência/frequência e erro agregado.
- Valor futuro: MAE, erro agregado, calibração por faixas e estabilidade entre cortes.
- Recomendação: Recall@K/NDCG@K entre compradores, cobertura, diversidade e cold start, com população total contextualizada.
- Economia: sensibilidade, seleção orçamentária e comparação com não agir.

## Relatório obrigatório por fase

Ao fim de cada fase, reportar:

- objetivo atendido;
- arquivos criados ou alterados;
- comandos executados e códigos de saída;
- registros antes/depois e motivo das perdas;
- métricas reais com população, janela e baseline;
- testes aprovados, falhos e não executados;
- premissas, limitações e decisões;
- critérios de aceite atendidos e pendências.

Nunca dizer que algo foi executado se apenas o comando foi escrito.

## Auditoria final

Antes de chamar o projeto de concluído, conferir com evidências:

1. chaves, cardinalidades e ausência de multiplicação de receita;
2. disponibilidade temporal de features, catálogo e agregados;
3. censura, maturidade dos alvos e separação cronológica;
4. pré-processamento e calibração sem teste contaminado;
5. baselines, incerteza, compra única e modelos rejeitados;
6. valor de compras separado de contribuição/lucro;
7. incentivo hipotético e orçamento coerente;
8. licença, atribuição e exposição pública minimizada;
9. reprodução em ambiente limpo e CI;
10. cinco páginas revisadas como usuário, incluindo estados vazios.
