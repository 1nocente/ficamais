# Fase 4 — Recomendação de categoria da próxima compra

## Pergunta e alvo

Para cada cliente elegível no corte, quais categorias ele compra nos
180 dias seguintes? O alvo é o conjunto de categorias de pedidos
elegíveis em `(corte, corte + 180 dias]`. O histórico usa somente
pedidos até o corte. Categoria é o nível principal porque produtos
individuais da Olist são esparsos demais para ranking honesto.

## Validação

Folds temporais de 180 dias iguais aos das Fases 2 e 3: seleção A
(teste 2017-12-01, população 37.883, recompradores 508), seleção B
(teste 2018-02-01, população 50.273, recompradores 586) e final
(teste 2018-03-01, população 56.630, recompradores 664). Melhor
baseline e melhor candidato foram escolhidos só nos folds de seleção,
por NDCG@10 médio com desempate por Recall@10; o fold final foi
avaliado uma vez, sem influenciar nenhuma escolha. As métricas de
ranking são médias sobre quem recomprou; população e denominadores
estão nos artefatos. São 72 categorias no catálogo avaliado.

## Métodos

Baselines: popularidade global até o corte; repetição das categorias
do próprio cliente completada por popularidade; transição
P(categoria seguinte | última categoria) estimada até o corte, com
suavização alpha=10 em direção à popularidade e fallback declarado
(fração em fallback no final: 2,19%; cold start sem histórico de
categoria: 1,80%). Candidatos, separados: item-item por cosseno de
coocorrência e fatoração implícita com TruncatedSVD (20 componentes,
log1p das contagens, seed 42), ambos com fallback de popularidade.
Categorias já compradas podem ser recomendadas; a variante excluindo
já compradas foi avaliada separadamente como diagnóstico.

## Resultados

Seleção (média A/B), NDCG@10 / Recall@10: repetição 0,449 / 0,698;
transição 0,438 / 0,700; popularidade 0,356 / 0,645; fatoração SVD
0,291 / 0,356; item-item cosseno 0,162 / 0,340. Melhor baseline:
repetição. Melhor candidato: fatoração SVD.

Fold final, NDCG@10 / Recall@10 / MAP@10 / cobertura top-10:
repetição 0,441 / 0,680 / 0,362 / 1,000; transição 0,428 / 0,678 /
0,347 / 0,375; popularidade 0,360 / 0,631 / 0,271 / 0,139; fatoração
SVD 0,278 / 0,329 / 0,259 / 0,889; item-item 0,153 / 0,309 / 0,104 /
0,847. A variante sem categorias já compradas caiu para NDCG@10
0,253 e Recall@10 0,452 no final: neste marketplace, a próxima
compra tende a repetir a categoria conhecida.

Bootstrap pareado por cliente no final (1.000 repetições, seed 42,
664 recompradores), candidato menos baseline: NDCG@10 diferença
média -0,163, IC95 [-0,183; -0,142]; Recall@10 diferença média
-0,350, IC95 [-0,392; -0,310].

## Decisão

Critérios pré-declarados: (1) NDCG@10 de seleção supera o melhor
baseline — não; (2) IC95 da diferença final de NDCG@10 com limite
inferior positivo — não; (3) Recall@10 final não pior que o baseline
— não; (4) cobertura top-10 de pelo menos 50% da do baseline — sim.
**Baseline vencedor: repetição. Candidato rejeitado.**

## Leitura e limitações

Com recompra rara e histórico curto por cliente, coocorrência e
fatoração não têm sinal suficiente para vencer "ofereça de novo o
que a pessoa já comprou". Isso é um resultado, não uma falha de
execução: a recomendação defensável hoje é repetição, com transição
como alternativa próxima. Métricas por K (1, 3, 5, 10), recortes
finais reconciliados e novidade estão em `artifacts/fase4_*`.
Ainda não há modelo serializado, política de incentivo ou dashboard.
