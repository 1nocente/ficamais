# Relatório Fase 1 — Preparação, coortes, censura, baselines RFM e Kaplan-Meier

## 1. Objetivo atendido e escopo não executado

A Fase 1 foi concluída com dados reais da Olist:

- **Tabela fato de pedidos**: 99.441 pedidos, `order_id` único, itens/pagamentos/reviews agregados por `order_id` antes dos joins, sem multiplicação de linhas ou receita.
- **Snapshots mensais cliente × corte**: 19 cortes (2017-02-01 a 2018-08-01) × 2 horizontes (90 e 180 dias) = 38 snapshots por modo (principal e sensibilidade delivered).
- **Baselines de recompra**: global, incidente/prevalente, compra única/recorrente, faixas de recência, frequência histórica 1/2/3+ e RFM, com numerador, denominador maduro, taxa e intervalo de Wilson.
- **Kaplan-Meier puro** (sem lifelines): população, eventos, censurados, sobrevivência, probabilidade acumulada e IC 95% (Greenwood + log-log) em 30/90/180/365 dias, com eventos em t=0 contados explicitamente.
- **Sensibilidade delivered separada**: snapshots, baselines e Kaplan-Meier próprios, com janela de confirmação explícita.

**Não executado:** modelo de recompra supervisionado, CLV, recomendação, política de incentivo, dashboard final, comunicação pública. Não houve commit, push ou avanço para a Fase 2.

## 2. Estado de baseline confirmado antes de editar

| Item | Valor |
|------|-------|
| Pasta | `C:\Users\!no¢\Documents\ficamais-scaffold-v0.2\ficamais` |
| Branch | `main` sincronizada com `origin/main` |
| Commit base | `5dd48f5 feat: conclui auditoria de qualidade da Fase 0` |
| Python | 3.15.3 |
| Testes antes da correção | 44 passando; Ruff limpo |
| CSVs em data/raw/ | 9 (ignorados pelo Git) |

## 3. O que estava errado e o que foi corrigido

| Problema encontrado | Correção aplicada |
|---------------------|-------------------|
| **Kaplan-Meier**: o script passava `tempo_ate_segunda_compra_dias` (NaN para quem não teve evento) como tempo de todos os clientes; a curva colapsava e as probabilidades reportadas (0,0021% em 30d; 0,0032% em 90/180/365d) eram incompatíveis com 2.875 eventos | `montar_tempos_eventos_km()` usa tempo de censura para não eventos e valida ausência de NaN; `preparar_dados_km()` passou para o módulo KM e exclui segunda compra após 2018-09-01 (1 caso); KM reorganizado com população em risco, eventos/censurados acumulados, sobrevivência, probabilidade acumulada e IC em 30/90/180/365 dias |
| **Eventos em t=0** não eram reportados explicitamente | Contagem explícita `eventos_em_t0` (893 no principal; 849 no delivered) e teste sintético com t=0 incluído no risco inicial |
| **Escala fração/percentual** não tinha teste que detectasse erro | Teste sintético calculado à mão verifica `probabilidade_evento` e `probabilidade_evento_percentual` (ex.: 13/21 = 61,9048%) e a curva completa |
| **Coortes imaturas**: positivos observados em janelas incompletas entravam no numerador/denominador de "maduros" em `taxa_recompra`, inflando 90/180 dias e criando a falsa anomalia do segmento frio | `construir_snapshot` grava `janela_completa`; `taxa_recompra` usa somente coortes completas no numerador/denominador; positivos de janela incompleta são reportados à parte (`positivos_janela_incompleta`) e não entram na taxa de horizonte fixo |
| **Alvo de snapshot imaturo** podia consumir compras após 2018-09-01 | Alvo limitado a `min(corte + horizonte, 2018-09-01)` |
| **Feature de entrega/atraso** filtrava compra `< corte`, mas não exigia entrega `< corte` | Exige `order_delivered_customer_date < corte` (ponto no tempo) |
| **Feature de review** usava a data da primeira review do pedido para incluir todas as reviews do pedido | Fato guarda `reviews_detalhe` (data, nota) por review; snapshot expande e filtra cada review com `data_review < corte` (392 pedidos tinham reviews com datas diferentes) |
| **Sensibilidade delivered** era apenas um stub que reutilizava o alvo principal | Pipeline delivered real: snapshots com `elegibilidade="delivered"` (história entregue confirmada `< corte`; alvo compra em `[corte, corte+horizonte)` e entrega confirmada `< min(corte+horizonte, 2018-09-01)`), baselines completos, RFM e KM separados |
| **Reconciliação** não explicava a métrica dos 79.038 nem trazia distribuição/recortes | `fase1_reconciliacao.json` documenta definição, distribuição, faixas, ausências, recortes por status e por tipo de pagamento; igualdade nunca é forçada |
| **Snapshots individuais** não eram persistidos | Gravados localmente em `data/processed/fase1/` (79 arquivos ignorados pelo Git), com `git check-ignore` comprovado |
| **Testes** não cobriam várias fronteiras e não verificavam artefatos sem IDs | 75 testes no total (29 existentes + 46 da Fase 1), incluindo fronteiras exatas, censura, review/entrega futuras, delivered, Wilson e KM à mão |

## 4. Decisões metodológicas aplicadas

- `customer_unique_id` é a pessoa; `customer_id` é a ligação do pedido.
- Itens, pagamentos, reviews e categorias agregados por `order_id` antes dos joins.
- Mercadoria, frete e pagamento são colunas separadas; nunca somados como receita/lucro.
- História estritamente `< corte`; alvo em `[corte, corte + horizonte)`; horizontes 90 e 180 dias.
- Cortes mensais no primeiro dia, 2017-02-01 a 2018-08-01 (19 cortes).
- Janela de observação `[2017-01-01, 2018-09-01)`; histórico anterior a 2017 preservado para classificar prevalente.
- Maduro somente se `corte + horizonte <= 2018-09-01`; janela incompleta é censurada, nunca rotulada como não recompra.
- Fuso horário desconhecido: timestamps tratados como registrados, sem assumir UTC.
- Compra elegível principal: status diferente de `canceled` e `unavailable`.
- Compra elegível delivered (sensibilidade): status `delivered` e `order_delivered_customer_date` não nula; janela de confirmação explícita: entrega confirmada `< corte + horizonte` (e antes de 2018-09-01) para o alvo; entrega confirmada `< corte` para a história.
- Sem scikit-learn, lifelines, DuckDB ou kagglehub.

## 5. Arquivos criados/alterados

### Código, testes e relatório

- `ficamais/preparacao.py` — fato de pedidos e agregações pré-join (inclui `montar_fato_pedidos` testável e `reviews_detalhe`).
- `ficamais/snapshots.py` — snapshots principal/delivered, censura, features point-in-time.
- `ficamais/baselines.py` — Wilson, taxas, RFM, baselines delivered.
- `ficamais/kaplan_meier.py` — KM puro, IC, helpers de entrada KM e `preparar_dados_km`.
- `scripts/executar_fase1.py` — execução reproduzível e geração de artefatos.
- `tests/test_preparacao.py` (6), `tests/test_snapshots.py` (16), `tests/test_baselines.py` (8), `tests/test_kaplan_meier.py` (12), `tests/test_artefatos_fase1.py` (4) — 46 testes da Fase 1.
- `reports/fase1-coortes-baselines.md` — este relatório.
- `README.md` e `artifacts/run_manifest.json` — status e manifesto atualizados.

### Artefatos agregados (sem IDs individuais)

- `artifacts/fase1_resumo.json`
- `artifacts/fase1_reconciliacao.json`
- `artifacts/fase1_coortes.csv`
- `artifacts/fase1_rfm_baseline.csv` (horizontes 90 e 180)
- `artifacts/fase1_kaplan_meier.csv` (curva)
- `artifacts/fase1_km_pontos.csv` (30/90/180/365)
- `artifacts/fase1_sensibilidade_delivered_coortes.csv`
- `artifacts/fase1_sensibilidade_delivered_rfm_baseline.csv`
- `artifacts/fase1_sensibilidade_delivered_km_curva.csv`
- `artifacts/fase1_sensibilidade_delivered_km_pontos.csv`

## 6. Reconciliação da fato

### Contagens e ausências

| Métrica | Valor |
|---------|-------|
| Pedidos | 99.441 |
| `order_id` único | Sim (0 duplicados) |
| Ausências nas chaves | 0 |
| Sem itens | 775 (unavailable 603, canceled 164, created 5, invoiced 2, shipped 1) |
| Sem pagamento | 1 (delivered 1) |
| Sem review | 768 (delivered 646, shipped 75, canceled 20, unavailable 14, processing 6, invoiced 5, created 2) |
| Soma mercadorias | 13.591.643,70 |
| Soma frete | 2.251.909,54 |
| Soma pago | 16.008.872,12 |

### Métrica dos 79.038 pedidos

A diferença é definida por pedido como `valor_pago - (valor_mercadorias + valor_frete)`. Os **79.038 pedidos** são os casos de **zero exato** nessa conta em ponto flutuante — igualdade aritmética entre o total pago e a soma de `price + freight_value` dos itens. Isso **não** significa que pagamento seja receita, lucro ou que a igualdade seja forçada; divergências foram preservadas.

| Estatística / faixa | Valor |
|---------------------|-------|
| Zero exato | 79.038 (79,48%) |
| Negativa | 9.741 |
| Positiva | 10.662 |
| `0 < |dif| <= 1,00` (pequena) | 19.381 |
| `|dif| > 1,00` (grande) | 1.022 |
| Mínimo / P25 / Mediana / P75 | -143,46 / 0,00 / 0,00 / 0,00 |
| P99 / Máximo / Máximo absoluto | 1,63 / 3.782,19 / 3.782,19 |
| Média | 1,66 |

### Recorte por status

| Status | N | Zero | Pequena (0<abs<=1) | Grande (abs>1) | Mediana | Média | Max abs |
|--------|---|------|--------------------|----------------|---------|-------|---------|
| approved | 2 | 1 | 1 | 0 | 0,00 | 0,00 | 0,00 |
| canceled | 625 | 367 | 95 | 163 | 0,00 | 59,79 | 3.184,34 |
| created | 5 | 0 | 0 | 5 | 137,60 | 137,62 | 245,85 |
| delivered | 96.478 | 77.282 | 18.949 | 247 | 0,00 | 0,03 | 182,81 |
| invoiced | 314 | 234 | 78 | 2 | 0,00 | 0,48 | 76,19 |
| processing | 301 | 248 | 53 | 0 | 0,00 | 0,00 | 0,00 |
| shipped | 1.107 | 900 | 205 | 2 | 0,00 | 0,08 | 77,73 |
| unavailable | 609 | 6 | 0 | 603 | 103,50 | 204,17 | 3.782,19 |

### Recorte por tipo de pagamento (pedido com tipo único; com múltiplos vai para `multiplos`)

| Tipo no pedido | N | Zero | Pequena | Grande | Mediana | Média | Max abs |
|----------------|---|------|---------|--------|---------|-------|---------|
| credit_card | 74.259 | 59.190 | 14.337 | 732 | 0,00 | 1,45 | 3.782,19 |
| boleto | 19.784 | 15.729 | 3.885 | 170 | 0,00 | 1,37 | 1.641,51 |
| multiplos | 2.246 | 1.685 | 537 | 24 | 0,00 | 1,88 | 934,09 |
| voucher | 1.621 | 1.220 | 320 | 81 | 0,00 | 14,39 | 3.184,34 |
| debit_card | 1.527 | 1.211 | 302 | 14 | 0,00 | 1,85 | 2.345,03 |
| not_defined | 3 | 3 | 0 | 0 | 0,00 | 0,00 | 0,00 |
| sem_pagamento | 1 | 0 | 0 | 1 | -143,46 | -143,46 | 143,46 |

Excluindo pedidos sem itens e sem pagamento: 98.665 pedidos; zero 79.035; pequena 19.381; grande 249; média 0,03; max abs 182,81. A maior parte das diferenças grandes vem de `unavailable`/`canceled` sem itens e de um pedido sem pagamento.

## 7. Snapshots mensais, censura e arquivos locais

- Por horizonte, a população agrega 709.798 observações cliente × corte (principal); 88.781 clientes únicos no horizonte 90 e 88.781 no 180.
- **Maturidade**: horizonte 90 tem janela completa até corte 2018-06-01; horizonte 180 até corte 2018-03-01. Cortes posteriores são censurados; positivos observados nessas janelas parciais aparecem em `positivos_janela_incompleta` e ficam fora da taxa de horizonte fixo.
- `artifacts/fase1_coortes.csv` traz 38 linhas (corte × horizonte) com totais, maduros, positivos, censurados, janela incompleta, positivos parciais, taxa e Wilson.
- `artifacts/fase1_sensibilidade_delivered_coortes.csv` traz o equivalente delivered (38 linhas).

### Arquivos individuais locais (ignorados pelo Git)

Foram gravados **79 arquivos** em `data/processed/fase1/` (143 MB locais, não versionados):

- `data/processed/fase1/fato_pedidos.pkl.gz` (1)
- `data/processed/fase1/principal/snapshot_YYYY-MM-DD_h{90,180}.csv.gz` (38)
- `data/processed/fase1/delivered/snapshot_YYYY-MM-DD_h{90,180}.csv.gz` (38)
- `data/processed/fase1/km_clientes_principal.csv.gz` e `km_clientes_delivered.csv.gz` (2)

Evidência de que não são versionáveis:

```
$ git check-ignore -v data/raw/olist_orders_dataset.csv \
    data/processed/fase1/fato_pedidos.pkl.gz \
    data/processed/fase1/principal/snapshot_2017-02-01_h90.csv.gz \
    data/processed/fase1/delivered/snapshot_2017-02-01_h90.csv.gz \
    data/processed/fase1/km_clientes_principal.csv.gz
.gitignore:11:data/raw/*	data/raw/olist_orders_dataset.csv
.gitignore:13:data/processed/*	data/processed/fase1/fato_pedidos.pkl.gz
.gitignore:13:data/processed/*	data/processed/fase1/principal/snapshot_2017-02-01_h90.csv.gz
.gitignore:13:data/processed/*	data/processed/fase1/delivered/snapshot_2017-02-01_h90.csv.gz
.gitignore:13:data/processed/*	data/processed/fase1/km_clientes_principal.csv.gz
$ git status --ignored -s data/processed
!! data/processed/fase1/
$ # verificação dos 79 arquivos gerados
$ find data/processed/fase1 -type f | while read f; do git check-ignore -q "$f" || echo "NAO IGNORADO: $f"; done
$ # resultado: 0 arquivos não ignorados (79 de 79 ignorados)
```

Nenhum desses arquivos aparece em `git status -sb` ou `git ls-files --others --exclude-standard`. A lista completa dos 79 nomes está no Apêndice A.

**Como a Fase 2 reproduz a base:** pode carregar os arquivos locais ignorados (`fato_pedidos.pkl.gz` e snapshots CSV.gz) ou reconstruir deterministicamente com `construir_fato_pedidos()` e `construir_todos_snapshots(fatop, horizontes=[90,180], elegibilidade="principal"|"delivered")`. O script `python scripts/executar_fase1.py` regenera tanto os artefatos agregados quanto as bases locais.

## 8. Kaplan-Meier principal (corrigido)

População: clientes incidentes observados com primeira compra elegível principal em `[2017-01-01, 2018-09-01)`. Evento: segunda compra elegível principal até 2018-09-01. Censura: `2018-09-01 - primeira compra` para quem não teve segunda compra.

| Métrica | Valor |
|---------|-------|
| Clientes | 94.697 |
| Eventos (segunda compra) | 2.874 |
| Censurados | 91.823 |
| Eventos em t=0 | 893 |
| Censurados em t=0 | 0 |
| Eventos após 2018-09-01 | excluídos (1 caso removido) |

`populacao_em_risco` em t = clientes com tempo observado >= t; `eventos_acumulados` e `censurados_acumulados` contam tempos <= t.

| Horizonte | População em risco | Eventos acum. | Censurados acum. | Sobrevivência S(t) | Prob. acum. evento | % evento | IC 95% evento (fração) | IC 95% evento (%) |
|-----------|--------------------|---------------|------------------|--------------------|--------------------|----------|------------------------|-------------------|
| 30d | 87.352 | 1.471 | 6.175 | 0,984349 | 0,015651 | 1,5651% | [0,014877; 0,016465] | [1,4877%; 1,6465%] |
| 90d | 75.091 | 1.971 | 17.778 | 0,978337 | 0,021663 | 2,1663% | [0,020735; 0,022632] | [2,0735%; 2,2632%] |
| 180d | 55.470 | 2.391 | 37.065 | 0,972108 | 0,027892 | 2,7892% | [0,026799; 0,029029] | [2,6799%; 2,9029%] |
| 365d | 20.923 | 2.795 | 71.120 | 0,961508 | 0,038492 | 3,8492% | [0,036985; 0,040060] | [3,6985%; 4,0060%] |

A curva não cruza 50% de sobrevivência; **mediana não é reportada**. A convenção de t=0 (eventos no mesmo dia entram no risco inicial) está implementada e testada.

## 9. Sensibilidade delivered (separada do resultado principal)

Definição: compra elegível somente `delivered` com entrega confirmada (`order_delivered_customer_date` não nula); história exige entrega confirmada `< corte`; alvo exige compra em `[corte, corte + horizonte)` e entrega confirmada `< min(corte + horizonte, 2018-09-01)` (janela de confirmação explícita). Possui snapshots, baselines e KM próprios; não se mistura ao principal.

### Kaplan-Meier delivered

| Métrica | Valor |
|---------|-------|
| Clientes | 93.029 |
| Eventos (segunda compra delivered) | 2.786 |
| Censurados | 90.243 |
| Eventos em t=0 | 849 |
| Censurados em t=0 | 0 |

| Horizonte | População em risco | Eventos acum. | Censurados acum. | S(t) | Prob. acum. evento | % evento | IC 95% evento (fração) | IC 95% evento (%) |
|-----------|--------------------|---------------|------------------|------|--------------------|----------|------------------------|-------------------|
| 30d | 85.836 | 1.418 | 6.074 | 0,984639 | 0,015361 | 1,5361% | [0,014587; 0,016175] | [1,4587%; 1,6175%] |
| 90d | 73.717 | 1.907 | 17.546 | 0,978649 | 0,021351 | 2,1351% | [0,020421; 0,022322] | [2,0421%; 2,2322%] |
| 180d | 54.434 | 2.317 | 36.500 | 0,972440 | 0,027560 | 2,7560% | [0,026462; 0,028702] | [2,6462%; 2,8702%] |
| 365d | 20.426 | 2.710 | 70.029 | 0,961938 | 0,038062 | 3,8062% | [0,036548; 0,039637] | [3,6548%; 3,9637%] |

### Baselines delivered

| Horizonte | Grupo | Maduros | Positivos | Taxa | Wilson 95% |
|-----------|-------|---------|-----------|------|------------|
| 90d | Global | 493.267 | 3.084 | 0,6252% | [0,6036%; 0,6476%] |
| 90d | Incidente observado | 488.779 | 3.057 | 0,6254% | [0,6037%; 0,6479%] |
| 90d | Prevalente | 4.488 | 27 | 0,6016% | [0,4138%; 0,8739%] |
| 90d | Compra única | 479.713 | 2.788 | 0,5812% | [0,5601%; 0,6031%] |
| 90d | Recorrente (2+) | 13.554 | 296 | 2,1839% | [1,9510%; 2,4438%] |
| 180d | Global | 295.478 | 3.804 | 1,2874% | [1,2474%; 1,3287%] |
| 180d | Incidente observado | 291.782 | 3.761 | 1,2890% | [1,2487%; 1,3306%] |
| 180d | Prevalente | 3.696 | 43 | 1,1634% | [0,8649%; 1,5634%] |
| 180d | Compra única | 287.723 | 3.495 | 1,2147% | [1,1753%; 1,2554%] |
| 180d | Recorrente (2+) | 7.755 | 309 | 3,9845% | [3,5715%; 4,4431%] |

Suporte delivered por horizonte: 658.125 observações cliente × corte (85.247 clientes únicos), dos quais 164.858 (90d) e 362.647 (180d) têm janela incompleta; positivos parciais (417 em 90d, 1.858 em 180d) ficam fora da taxa de horizonte fixo.

#### Faixas de recência delivered

| Faixa | 90d Maduros | 90d Pos. | 90d Taxa | 90d Wilson 95% | 180d Maduros | 180d Pos. | 180d Taxa | 180d Wilson 95% |
|-------|-------------|----------|----------|----------------|--------------|-----------|-----------|-----------------|
| 0–30 | 45.804 | 463 | 1,0108% | [0,9232%; 1,1066%] | 33.622 | 606 | 1,8024% | [1,6656%; 1,9502%] |
| 31–90 | 128.999 | 937 | 0,7264% | [0,6815%; 0,7742%] | 89.336 | 1.253 | 1,4026% | [1,3275%; 1,4818%] |
| 91–180 | 145.439 | 878 | 0,6037% | [0,5652%; 0,6448%] | 91.297 | 1.155 | 1,2651% | [1,1946%; 1,3397%] |
| 181–365 | 146.407 | 710 | 0,4849% | [0,4506%; 0,5219%] | 77.057 | 749 | 0,9720% | [0,9051%; 1,0438%] |
| >365 | 26.618 | 96 | 0,3607% | [0,2955%; 0,4402%] | 4.166 | 41 | 0,9842% | [0,7263%; 1,3323%] |

#### Frequência histórica delivered

| Frequência | 90d Maduros | 90d Pos. | 90d Taxa | 90d Wilson 95% | 180d Maduros | 180d Pos. | 180d Taxa | 180d Wilson 95% |
|------------|-------------|----------|----------|----------------|--------------|-----------|-----------|-----------------|
| 1 compra | 479.713 | 2.788 | 0,5812% | [0,5601%; 0,6031%] | 287.723 | 3.495 | 1,2147% | [1,1753%; 1,2554%] |
| 2 compras | 12.465 | 209 | 1,6767% | [1,4657%; 1,9174%] | 7.125 | 235 | 3,2982% | [2,9081%; 3,7387%] |
| 3+ compras | 1.089 | 87 | 7,9890% | [6,5224%; 9,7509%] | 630 | 74 | 11,7460% | [9,4607%; 14,4951%] |

#### Baseline RFM delivered (mesmas regras pré-declaradas)

Suporte = observações cliente × corte no segmento; % população sobre 658.125 observações por horizonte.

| Horizonte | Segmento | Suporte | Clientes únicos | % pop. | Maduros | Positivos | Taxa | Wilson 95% |
|-----------|----------|---------|-----------------|--------|---------|-----------|------|------------|
| 90d | alto_valor | 1.693 | 1.615 | 0,26% | 1.383 | 64 | 4,6276% | [3,6405%; 5,8661%] |
| 90d | medio | 218.225 | 84.814 | 33,16% | 181.219 | 1.452 | 0,8012% | [0,7612%; 0,8433%] |
| 90d | baixo | 381.157 | 67.486 | 57,92% | 284.047 | 1.472 | 0,5182% | [0,4925%; 0,5453%] |
| 90d | frio | 57.050 | 17.083 | 8,67% | 26.618 | 96 | 0,3607% | [0,2955%; 0,4402%] |
| 180d | alto_valor | 1.693 | 1.615 | 0,26% | 984 | 70 | 7,1138% | [5,6689%; 8,8922%] |
| 180d | medio | 218.225 | 84.814 | 33,16% | 126.127 | 1.901 | 1,5072% | [1,4414%; 1,5759%] |
| 180d | baixo | 381.157 | 67.486 | 57,92% | 164.201 | 1.792 | 1,0913% | [1,0422%; 1,1428%] |
| 180d | frio | 57.050 | 17.083 | 8,67% | 4.166 | 41 | 0,9842% | [0,7263%; 1,3323%] |

Artefatos delivered: `fase1_sensibilidade_delivered_coortes.csv`, `fase1_sensibilidade_delivered_km_curva.csv`, `fase1_sensibilidade_delivered_km_pontos.csv`, `fase1_sensibilidade_delivered_rfm_baseline.csv` e seção `sensibilidade_delivered` de `fase1_resumo.json`.

## 10. Baselines principais completos (denominador maduro)

Unidade: **observação cliente × corte** (a mesma pessoa pode aparecer em vários cortes). Denominador e numerador usam somente coortes com `janela_completa=True`; positivos de janela incompleta aparecem separados nos artefatos.

### Global, incidente/prevalente e compra única/recorrente

| Horizonte | Dimensão | Maduros | Positivos | Taxa | Wilson 95% |
|-----------|----------|---------|-----------|------|------------|
| 90d | Global | 538.252 | 3.884 | 0,7216% | [0,6993%; 0,7446%] |
| 90d | Incidente observado | 533.271 | 3.854 | 0,7227% | [0,7003%; 0,7458%] |
| 90d | Prevalente | 4.981 | 30 | 0,6023% | [0,4222%; 0,8585%] |
| 90d | Compra única | 523.060 | 3.491 | 0,6674% | [0,6457%; 0,6898%] |
| 90d | Recorrente (2+) | 15.192 | 393 | 2,5869% | [2,3462%; 2,8516%] |
| 180d | Global | 327.587 | 4.489 | 1,3703% | [1,3311%; 1,4107%] |
| 180d | Incidente observado | 323.485 | 4.442 | 1,3732% | [1,3336%; 1,4139%] |
| 180d | Prevalente | 4.102 | 47 | 1,1458% | [0,8628%; 1,5202%] |
| 180d | Compra única | 318.680 | 4.108 | 1,2891% | [1,2505%; 1,3288%] |
| 180d | Recorrente (2+) | 8.907 | 381 | 4,2775% | [3,8766%; 4,7178%] |

### Faixas de recência

| Faixa | 90d Maduros | 90d Pos. | 90d Taxa | 90d Wilson 95% | 180d Maduros | 180d Pos. | 180d Taxa | 180d Wilson 95% |
|-------|-------------|----------|----------|----------------|--------------|-----------|-----------|-----------------|
| 0–30 | 79.450 | 901 | 1,1340% | [1,0627%; 1,2101%] | 58.572 | 1.091 | 1,8627% | [1,7563%; 1,9754%] |
| 31–90 | 132.809 | 1.075 | 0,8094% | [0,7626%; 0,8591%] | 91.895 | 1.329 | 1,4462% | [1,3710%; 1,5255%] |
| 91–180 | 148.412 | 994 | 0,6698% | [0,6295%; 0,7125%] | 93.404 | 1.225 | 1,3115% | [1,2405%; 1,3865%] |
| 181–365 | 149.921 | 807 | 0,5383% | [0,5025%; 0,5766%] | 79.278 | 801 | 1,0104% | [0,9431%; 1,0824%] |
| >365 | 27.660 | 107 | 0,3868% | [0,3203%; 0,4672%] | 4.438 | 43 | 0,9689% | [0,7201%; 1,3025%] |

### Frequência histórica

| Frequência | 90d Maduros | 90d Pos. | 90d Taxa | 90d Wilson 95% | 180d Maduros | 180d Pos. | 180d Taxa | 180d Wilson 95% |
|------------|-------------|----------|----------|----------------|--------------|-----------|-----------|-----------------|
| 1 compra | 523.060 | 3.491 | 0,6674% | [0,6457%; 0,6898%] | 318.680 | 4.108 | 1,2891% | [1,2505%; 1,3288%] |
| 2 compras | 13.986 | 287 | 2,0521% | [1,8299%; 2,3005%] | 8.208 | 291 | 3,5453% | [3,1665%; 3,9676%] |
| 3+ compras | 1.206 | 106 | 8,7894% | [7,3194%; 10,5211%] | 699 | 90 | 12,8755% | [10,5940%; 15,5629%] |

### Baseline RFM (regras pré-declaradas, não otimizadas pelo desfecho)

Ordem de avaliação: `alto_valor` → `frio` → `medio` → `baixo`.

- `alto_valor`: recência <= 30 dias **e** frequência histórica >= 2.
- `frio`: recência > 365 dias (independente da frequência).
- `medio`: recência <= 90 dias **ou** frequência >= 2 (remanescentes).
- `baixo`: recência > 90 dias **e** frequência == 1 (remanescentes).

Suporte = observações cliente × corte no segmento; % população sobre 709.798 observações por horizonte.

| Horizonte | Segmento | Suporte | Clientes únicos | % pop. | Maduros | Positivos | Taxa | Wilson 95% |
|-----------|----------|---------|-----------------|--------|---------|-----------|------|------------|
| 90d | alto_valor | 2.943 | 2.700 | 0,41% | 2.505 | 130 | 5,1896% | [4,3876%; 6,1289%] |
| 90d | medio | 258.957 | 88.443 | 36,48% | 217.876 | 1.976 | 0,9069% | [0,8680%; 0,9476%] |
| 90d | baixo | 388.933 | 68.751 | 54,79% | 290.211 | 1.671 | 0,5758% | [0,5489%; 0,6040%] |
| 90d | frio | 58.965 | 17.549 | 8,31% | 27.660 | 107 | 0,3868% | [0,3203%; 0,4672%] |
| 180d | alto_valor | 2.943 | 2.700 | 0,41% | 1.809 | 135 | 7,4627% | [6,3398%; 8,7659%] |
| 180d | medio | 258.957 | 88.443 | 36,48% | 153.028 | 2.404 | 1,5710% | [1,5099%; 1,6345%] |
| 180d | baixo | 388.933 | 68.751 | 54,79% | 168.312 | 1.907 | 1,1330% | [1,0836%; 1,1847%] |
| 180d | frio | 58.965 | 17.549 | 8,31% | 4.438 | 43 | 0,9689% | [0,7201%; 1,3025%] |

**Por que o frio não é mais maior que médio/baixo:** a taxa anterior de 4,415% era artefato de incluir positivos de janelas imaturas (2018-04 a 2018-08) no numerador/denominador de maduros. Corrigido, o frio fica abaixo de médio e baixo nos dois horizontes e a taxa decresce com a recência. No frio de 180 dias, 97,8% do suporte é frequência 1 (4.352 maduros, 43 positivos, 0,9881% [0,7344%; 1,3282%]); frequência 2 tem 73 maduros e 0 positivos (IC superior 5,0%); 3+ tem 13 maduros e 0 positivos (IC superior 22,8%) — suporte pequeno, sem sinal de taxa superior. As regras não foram alteradas nem otimizadas.

## 11. Testes: mapa dos cenários obrigatórios

Total: **75 testes** = 29 existentes + 46 da Fase 1. Todos sintéticos e sem dependência de `data/raw/`.

| Cenário obrigatório | Teste(s) |
|---------------------|----------|
| Sem duplicar/multiplicar valores pela agregação pré-join | `test_agregar_itens_nao_duplica_pedido`, `test_agregar_pagamentos_nao_duplica_pedido`, `test_agregar_reviews_nao_duplica_pedido`, `test_montar_fato_pedidos_preserva_ausencias_e_nao_multiplica_valores` |
| Pedido sem itens/pagamento/review preservado com flags | `test_pedido_sem_itens_preservado_com_flag` (+ `sem_itens`, `sem_pagamento`, `sem_review` no teste de montagem da fato) |
| Compra exatamente no corte entra no alvo, não na história | `test_compra_exatamente_no_corte_entra_no_alvo_nao_historia` |
| Compra exatamente em corte+horizonte fica fora do alvo | `test_compra_exatamente_em_corte_mais_horizonte_fora_do_alvo` |
| Snapshot imaturo censurado, não negativo | `test_snapshot_imaturo_eh_censurado_nao_negativo`, `test_taxa_recompra_exclui_janela_incompleta_do_denominador` |
| Alvo limitado a 2018-09-01 (compra posterior não conta) | `test_alvo_limitado_fim_observacao_ignora_compra_apos_2018_09_01` |
| Review depois do corte excluída | `test_review_depois_do_corte_nao_entra_feature`, `test_review_futura_sem_detalhe_tambem_excluida` |
| Entrega/atraso depois do corte excluída | `test_entrega_atraso_depois_do_corte_nao_entra_feature` |
| Prevalente vs incidente | `test_classificar_cliente_*` (3), `test_snapshot_classifica_incidente_e_prevalente` |
| Sensibilidade delivered (história/alvo/janela) | `test_snapshot_elegibilidade_delivered_confirmacao_antes_do_corte_e_janela`, `test_preparar_dados_km_delivered_exige_entrega_confirmada` |
| Wilson calculado à mão | `test_intervalo_wilson_exemplo_calculado_a_mao` (3/10 = [0,107791; 0,603222]) |
| Kaplan-Meier sintético à mão com censura e escala | `test_km_exemplo_calculado_a_mao_com_censura_t0_e_escala` |
| Kaplan-Meier com t=0 | `test_km_evento_em_t_zero`, `test_km_exemplo_calculado_a_mao_com_censura_t0_e_escala` |
| KM com censura / sem eventos / não cruza 50% / IC | `test_km_com_censura`, `test_km_sem_eventos`, `test_km_curva_nao_cruza_50`, `test_km_intervalo_confianca_presente` |
| KM usa tempo de censura e rejeita NaN | `test_montar_tempos_eventos_usa_tempo_de_censura_para_nao_evento`, `test_km_rejeita_nan_em_tempo` |
| KM ignora segunda compra após 2018-09-01 e pré-2017 | `test_preparar_dados_km_principal_ignora_pos_observacao_e_pre2017` |
| Artefatos agregados sem colunas/valores de ID individual | `test_artefatos_csv_sem_colunas_de_id_individual`, `test_artefatos_texto_sem_ids_de_32_hex`, `test_resumo_json_nao_tem_valores_individuais` |

## 12. Comandos executados e códigos de saída

| Comando | Código | Resultado |
|---------|--------|-----------|
| `python scripts/executar_fase1.py` | 0 | Fato 99.441 pedidos; 38 snapshots principal + 38 delivered; 79 arquivos locais ignorados; KM principal e delivered calculados |
| `pytest -q` | 0 | 75 testes aprovados, 0 falhos |
| `ruff check .` | 0 | All checks passed |
| `git status -sb` | 0 | `## main...origin/main`; `README.md` e `artifacts/run_manifest.json` modificados; 21 arquivos novos não rastreados; nenhum dado bruto/individual listado |
| `git diff --stat` | 0 | `README.md` e `artifacts/run_manifest.json` modificados (2 arquivos, 568 inserções, 30 remoções) |
| `git diff --name-only` | 0 | `README.md`, `artifacts/run_manifest.json` |
| `git ls-files --others --exclude-standard` | 0 | 10 artefatos agregados, 5 módulos/script, 5 arquivos de teste, 1 relatório |
| `git check-ignore -v` | 0 | data/raw/* e data/processed/* ignorados (79/79 arquivos locais); `.gitignore` também cobre outputs/* |

## 13. Git: estado real, diff e confirmação de privacidade

```
$ git status -sb
## main...origin/main
 M README.md
 M artifacts/run_manifest.json
?? artifacts/fase1_coortes.csv
?? artifacts/fase1_kaplan_meier.csv
?? artifacts/fase1_km_pontos.csv
?? artifacts/fase1_reconciliacao.json
?? artifacts/fase1_resumo.json
?? artifacts/fase1_rfm_baseline.csv
?? artifacts/fase1_sensibilidade_delivered_coortes.csv
?? artifacts/fase1_sensibilidade_delivered_km_curva.csv
?? artifacts/fase1_sensibilidade_delivered_km_pontos.csv
?? artifacts/fase1_sensibilidade_delivered_rfm_baseline.csv
?? ficamais/baselines.py
?? ficamais/kaplan_meier.py
?? ficamais/preparacao.py
?? ficamais/snapshots.py
?? reports/fase1-coortes-baselines.md
?? scripts/executar_fase1.py
?? tests/test_artefatos_fase1.py
?? tests/test_baselines.py
?? tests/test_kaplan_meier.py
?? tests/test_preparacao.py
?? tests/test_snapshots.py

$ git diff --stat
 README.md                   |  10 +-
 artifacts/run_manifest.json | 588 ++++++++++++++++++++++++++++++++++++++++++--
 2 files changed, 568 insertions(+), 30 deletions(-)

$ git diff --name-only
README.md
artifacts/run_manifest.json

$ git ls-files --others --exclude-standard
artifacts/fase1_coortes.csv
artifacts/fase1_kaplan_meier.csv
artifacts/fase1_km_pontos.csv
artifacts/fase1_reconciliacao.json
artifacts/fase1_resumo.json
artifacts/fase1_rfm_baseline.csv
artifacts/fase1_sensibilidade_delivered_coortes.csv
artifacts/fase1_sensibilidade_delivered_km_curva.csv
artifacts/fase1_sensibilidade_delivered_km_pontos.csv
artifacts/fase1_sensibilidade_delivered_rfm_baseline.csv
ficamais/baselines.py
ficamais/kaplan_meier.py
ficamais/preparacao.py
ficamais/snapshots.py
reports/fase1-coortes-baselines.md
scripts/executar_fase1.py
tests/test_artefatos_fase1.py
tests/test_baselines.py
tests/test_kaplan_meier.py
tests/test_preparacao.py
tests/test_snapshots.py
```

Correção da inconsistência do relatório anterior: o relatório antigo dizia "diff stat vazio", mas `README.md` e `artifacts/run_manifest.json` já estavam modificados; agora o estado real está acima. O aviso de CRLF do Git para `artifacts/run_manifest.json` é apenas normalização de fim de linha, não altera o conteúdo JSON.

- Nenhum CSV bruto, snapshot individual, tabela fato individual, ID completo de cliente/pedido, texto de review, token ou segredo aparece em `git status -sb` como arquivável.
- `data/raw/` e `data/processed/` estão ignorados pelo Git; os 79 arquivos individuais ficam apenas localmente em `data/processed/fase1/`.
- Validação automática dos artefatos (teste e script) confirma ausência de colunas de ID e de tokens de 32 hex.
- Os artefatos agregados contêm somente contagens, taxas, intervalos e estatísticas.

## 14. Critérios de aceite reavaliados um a um

| Critério | Status | Evidência |
|----------|--------|-----------|
| Fato reconcilia 99.441 pedidos e `order_id` único | Atendido | Seção 6; `artifacts/fase1_reconciliacao.json` |
| Joins preservam pedidos e valores por dimensão | Atendido | 99.441 antes/depois; teste `montar_fato_pedidos` sintético com múltiplos itens/pagamentos/reviews sem multiplicar |
| Snapshots mensais com população, positivos, censurados e maturidade explícitos | Atendido | `fase1_coortes.csv` (38 linhas) e delivered (38 linhas); `janela_completa` explícita |
| Nenhum evento futuro altera feature passada nos testes | Atendido | Testes de fronteira, review futura, entrega futura; `reviews_detalhe` point-in-time |
| Baselines com numerador, denominador maduro, taxa e incerteza | Atendido | Seção 10 e 9; todos os recortes com Wilson |
| Kaplan-Meier com população em risco, eventos, censurados, sobrevivência, probabilidade e IC em 30/90/180/365 | Atendido | Seção 8; `fase1_km_pontos.csv`, `fase1_kaplan_meier.csv` |
| Eventos em t=0 contados e convenção testada | Atendido | 893 principal / 849 delivered; testes específicos |
| Sensibilidade delivered executada separadamente (global 90/180, incidente/prevalente, única/recorrente, KM) | Atendido | Seção 9; artefatos delivered separados |
| Relatório separa resultado principal, sensibilidade e limitações | Atendido | Este relatório |
| Artefatos versionáveis são agregados sem IDs | Atendido | Seção 13 e testes `test_artefatos_*` |
| Fato/snapshots individuais em caminho ignorado e não versionável | Atendido | 79 arquivos em data/processed/fase1; `git check-ignore` e `git status --ignored` |
| Testes e Ruff passam | Atendido | 75 testes aprovados; Ruff limpo |
| README não promete modelo/dashboard inexistentes | Atendido | README com status honesto; roadmap Fase 0/1 marcadas, Fase 2+ abertas |
| Nenhum commit/push nem avanço para Fase 2 | Atendido | Confirmação abaixo |

## 15. Limitações e riscos para a Fase 2

- Recompra bruta baixa (0,72% em 90d; 1,37% em 180d no principal), com forte desbalanceamento para modelos supervisionados.
- RFM usa regras pré-declaradas simples; segmento `alto_valor` tem suporte pequeno (2.943 observações; 0,41% da população) e IC mais largo.
- Fuso horário desconhecido; janelas tratadas como timestamps registrados.
- `review_id` não é único na fonte; features de review usam por pedido/review data e nota, sem texto de review.
- Pedidos sem itens (775), sem pagamento (1) e sem review (768) permanecem com flags; divergências de pagamento não foram corrigidas à força.
- Sensibilidade delivered exige confirmação de entrega dentro do horizonte; 59 pedidos delivered têm entrega após 2018-09-01 e 8 não têm data de entrega, ficando fora do alvo/história delivered.
- Clientes prevalentes têm histórico truncado à esquerda; classificação separada, mas interpretação causal exige cautela.
- Base Olist não tem campanha randomizada nem custo/margem real; limitações para incentivo/uplift e economia nas fases seguintes.

## 16. Confirmação

- Não houve commit.
- Não houve push.
- Não houve avanço para a Fase 2, modelo treinado, CLV, recomendação, incentivo ou dashboard.
- Pedro revisará o diff e decidirá o commit.

---
*Nenhum segredo, credencial, dado inventado ou resultado de modelo. Fase 1 corrigida e evidenciada; aguardando revisão do Pedro.*

## Apêndice A — lista dos 79 arquivos individuais locais (ignorados pelo Git)

```text
data/processed/fase1/delivered/snapshot_2017-02-01_h180.csv.gz
data/processed/fase1/delivered/snapshot_2017-02-01_h90.csv.gz
data/processed/fase1/delivered/snapshot_2017-03-01_h180.csv.gz
data/processed/fase1/delivered/snapshot_2017-03-01_h90.csv.gz
data/processed/fase1/delivered/snapshot_2017-04-01_h180.csv.gz
data/processed/fase1/delivered/snapshot_2017-04-01_h90.csv.gz
data/processed/fase1/delivered/snapshot_2017-05-01_h180.csv.gz
data/processed/fase1/delivered/snapshot_2017-05-01_h90.csv.gz
data/processed/fase1/delivered/snapshot_2017-06-01_h180.csv.gz
data/processed/fase1/delivered/snapshot_2017-06-01_h90.csv.gz
data/processed/fase1/delivered/snapshot_2017-07-01_h180.csv.gz
data/processed/fase1/delivered/snapshot_2017-07-01_h90.csv.gz
data/processed/fase1/delivered/snapshot_2017-08-01_h180.csv.gz
data/processed/fase1/delivered/snapshot_2017-08-01_h90.csv.gz
data/processed/fase1/delivered/snapshot_2017-09-01_h180.csv.gz
data/processed/fase1/delivered/snapshot_2017-09-01_h90.csv.gz
data/processed/fase1/delivered/snapshot_2017-10-01_h180.csv.gz
data/processed/fase1/delivered/snapshot_2017-10-01_h90.csv.gz
data/processed/fase1/delivered/snapshot_2017-11-01_h180.csv.gz
data/processed/fase1/delivered/snapshot_2017-11-01_h90.csv.gz
data/processed/fase1/delivered/snapshot_2017-12-01_h180.csv.gz
data/processed/fase1/delivered/snapshot_2017-12-01_h90.csv.gz
data/processed/fase1/delivered/snapshot_2018-01-01_h180.csv.gz
data/processed/fase1/delivered/snapshot_2018-01-01_h90.csv.gz
data/processed/fase1/delivered/snapshot_2018-02-01_h180.csv.gz
data/processed/fase1/delivered/snapshot_2018-02-01_h90.csv.gz
data/processed/fase1/delivered/snapshot_2018-03-01_h180.csv.gz
data/processed/fase1/delivered/snapshot_2018-03-01_h90.csv.gz
data/processed/fase1/delivered/snapshot_2018-04-01_h180.csv.gz
data/processed/fase1/delivered/snapshot_2018-04-01_h90.csv.gz
data/processed/fase1/delivered/snapshot_2018-05-01_h180.csv.gz
data/processed/fase1/delivered/snapshot_2018-05-01_h90.csv.gz
data/processed/fase1/delivered/snapshot_2018-06-01_h180.csv.gz
data/processed/fase1/delivered/snapshot_2018-06-01_h90.csv.gz
data/processed/fase1/delivered/snapshot_2018-07-01_h180.csv.gz
data/processed/fase1/delivered/snapshot_2018-07-01_h90.csv.gz
data/processed/fase1/delivered/snapshot_2018-08-01_h180.csv.gz
data/processed/fase1/delivered/snapshot_2018-08-01_h90.csv.gz
data/processed/fase1/fato_pedidos.pkl.gz
data/processed/fase1/km_clientes_delivered.csv.gz
data/processed/fase1/km_clientes_principal.csv.gz
data/processed/fase1/principal/snapshot_2017-02-01_h180.csv.gz
data/processed/fase1/principal/snapshot_2017-02-01_h90.csv.gz
data/processed/fase1/principal/snapshot_2017-03-01_h180.csv.gz
data/processed/fase1/principal/snapshot_2017-03-01_h90.csv.gz
data/processed/fase1/principal/snapshot_2017-04-01_h180.csv.gz
data/processed/fase1/principal/snapshot_2017-04-01_h90.csv.gz
data/processed/fase1/principal/snapshot_2017-05-01_h180.csv.gz
data/processed/fase1/principal/snapshot_2017-05-01_h90.csv.gz
data/processed/fase1/principal/snapshot_2017-06-01_h180.csv.gz
data/processed/fase1/principal/snapshot_2017-06-01_h90.csv.gz
data/processed/fase1/principal/snapshot_2017-07-01_h180.csv.gz
data/processed/fase1/principal/snapshot_2017-07-01_h90.csv.gz
data/processed/fase1/principal/snapshot_2017-08-01_h180.csv.gz
data/processed/fase1/principal/snapshot_2017-08-01_h90.csv.gz
data/processed/fase1/principal/snapshot_2017-09-01_h180.csv.gz
data/processed/fase1/principal/snapshot_2017-09-01_h90.csv.gz
data/processed/fase1/principal/snapshot_2017-10-01_h180.csv.gz
data/processed/fase1/principal/snapshot_2017-10-01_h90.csv.gz
data/processed/fase1/principal/snapshot_2017-11-01_h180.csv.gz
data/processed/fase1/principal/snapshot_2017-11-01_h90.csv.gz
data/processed/fase1/principal/snapshot_2017-12-01_h180.csv.gz
data/processed/fase1/principal/snapshot_2017-12-01_h90.csv.gz
data/processed/fase1/principal/snapshot_2018-01-01_h180.csv.gz
data/processed/fase1/principal/snapshot_2018-01-01_h90.csv.gz
data/processed/fase1/principal/snapshot_2018-02-01_h180.csv.gz
data/processed/fase1/principal/snapshot_2018-02-01_h90.csv.gz
data/processed/fase1/principal/snapshot_2018-03-01_h180.csv.gz
data/processed/fase1/principal/snapshot_2018-03-01_h90.csv.gz
data/processed/fase1/principal/snapshot_2018-04-01_h180.csv.gz
data/processed/fase1/principal/snapshot_2018-04-01_h90.csv.gz
data/processed/fase1/principal/snapshot_2018-05-01_h180.csv.gz
data/processed/fase1/principal/snapshot_2018-05-01_h90.csv.gz
data/processed/fase1/principal/snapshot_2018-06-01_h180.csv.gz
data/processed/fase1/principal/snapshot_2018-06-01_h90.csv.gz
data/processed/fase1/principal/snapshot_2018-07-01_h180.csv.gz
data/processed/fase1/principal/snapshot_2018-07-01_h90.csv.gz
data/processed/fase1/principal/snapshot_2018-08-01_h180.csv.gz
data/processed/fase1/principal/snapshot_2018-08-01_h90.csv.gz
```
