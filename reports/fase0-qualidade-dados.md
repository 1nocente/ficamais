# Relatório Fase 0 — Fonte, contrato e qualidade dos dados

## 1. Objetivo atendido

A Fase 0 foi concluída com medições reais da base Olist. Foram registrados:
- fonte, licença, método de download e hashes SHA-256 dos 9 CSVs;
- validação do contrato de colunas contra `ficamais/dados.py`;
- contagens e grão por tabela, com estatísticas detalhadas de duplicatas;
- qualidade: ausências, duplicatas, chaves, órfãos e datas inválidas;
- período coberto, status dos pedidos, comparação de janelas e anomalias de cronologia;
- recompra bruta com denominadores explícitos (clientes únicos, não pedidos);
- cardinalidades e risco de join (número real de linhas de join direto, não apenas fatores separados).

Não foram construídas coortes de modelagem, modelo de recompra, CLV, recomendação, dashboard final nem comunicação pública.

## 2. Baseline confirmado

| Item | Valor |
|------|-------|
| Pasta | `C:\Users\!no¢\Documents\ficamais-scaffold-v0.2\ficamais` |
| Branch | `main` |
| Commit base | `a5692d7 feat: scaffold inicial do FicaMais v0.2` |
| Árvore inicial | Limpa no início da rodada anterior |
| Python | 3.15.3 (Git Bash do Windows) |
| Ambiente | `.venv` existente, dependências dev instaladas |
| `pytest -q` | 29 testes aprovados (17 existentes + 12 novos em `tests/test_fase0.py`) |
| `ruff check .` | All checks passed! |
| `.gitattributes` | Força LF |
| `pyproject.toml` | `license = "MIT"`, `setuptools>=77`, `requires-python = ">=3.11"` |

## 3. Fonte, licença, método de download e hashes

| Campo | Valor |
|-------|-------|
| Origem | Brazilian E-Commerce Public Dataset by Olist |
| Plataforma | Kaggle (`olistbr/brazilian-ecommerce`) |
| Método de download | `kagglehub.dataset_download`, executado localmente pelo Pedro |
| Data de obtenção | 2026-12-25 |
| Licença dos dados | CC BY-NC-SA 4.0 (atribuição, não comercial, compartilhar sob mesma licença) |
| Licença do código | MIT (separada da licença dos dados) |
| Uso planejado | Portfólio não comercial, com atribuição à Olist |
| Versão do dataset | Não identificada (cache/manifesto do kagglehub não provou versão) |
| `kagglehub` como dependência | Não adicionado ao projeto; usado apenas para download local |

### Hashes SHA-256, tamanho e linhas por CSV

| Arquivo | Tamanho (bytes) | Linhas | SHA-256 |
|-------|----------------|--------|---------|
| `olist_orders_dataset.csv` | 17.654.914 | 99.441 | `8df58ef3d2d7e9944010f7beecd9b75367f5588ec6e3c91cec19ae3345ef9ecf` |
| `olist_customers_dataset.csv` | 9.033.957 | 99.441 | `983a422239e1712ded753b3bf9ecf47dc73f144d306029dcfa99e70a226883d2` |
| `olist_order_items_dataset.csv` | 15.438.671 | 112.650 | `0bc4d068c4fe38cbb01bd90e8746e3c613fe7b4baef75fab7b0e329701c3e279` |
| `olist_order_payments_dataset.csv` | 5.777.138 | 103.886 | `4f713964f2815dbbaa40b9488268c55aac3627bfce5aa96cf58d1f3616de3cc0` |
| `olist_order_reviews_dataset.csv` | 14.451.670 | 104.719 | `012b61c7593e34f51fa614efdf802b9c7056ce6aae5307ddb93236e7cfc797d7` |
| `olist_products_dataset.csv` | 2.379.446 | 32.951 | `3e6569628a17fbc75fd206ee357b59e20364b9afa90f5b6cd5b4d624c58aa9cc` |
| `olist_sellers_dataset.csv` | 174.703 | 3.095 | `1f643d2b950373b85735e7794b20986f528d7a000432e7c6f9bcbb44d0846a0e` |
| `olist_geolocation_dataset.csv` | 61.273.883 | 1.000.163 | `b514f6fc991b9566aeba02aa5d67e2c3630f034b60a0e05aa0d082a3b66d88d6` |
| `product_category_name_translation.csv` | 2.613 | 71 | `a81f0d1f27b27e7293f761bc79e3ce8f348ee39c4b3ed3e49bde38f478586278` |

Os CSVs brutos são ignorados pelo Git (não versionados). O relatório de auditoria completo está em `artifacts/fase0_auditoria.json` (apenas agregados, sem dados brutos nem segredos).

## 4. Arquivos criados ou alterados

### Criados nesta rodada
- `scripts/auditar_fase0.py` — script de auditoria reproduzível da Fase 0
- `artifacts/fase0_auditoria.json` — resultado agregado da auditoria (sem dados brutos)
- `tests/test_fase0.py` — testes focados para funções puras do script de auditoria
- `artifacts/run_manifest.json` — atualizado (versão 3, com hashes e status concluído)

### Alterados nesta rodada
- `reports/fase0-qualidade-dados.md` — atualizado (substitui versão anterior)
- `artifacts/run_manifest.json` — atualizado (versão 3)

Nenhum arquivo existente do scaffold foi modificado.

## 5. Comandos executados e códigos de saída

| Comando | Código de saída | Resultado |
|---------|----------------|-----------|
| `pwd && python --version && git status -sb && git log --oneline -1` | 0 | Pasta ficamais, Python 3.15.3, branch main, commit a5692d7 |
| `python scripts/preparar_dados.py` | 0 | 9 CSVs presentes, todas as colunas obrigatórias OK |
| `python scripts/auditar_fase0.py` | 0 | Auditoria completa executada; relatório em `artifacts/fase0_auditoria.json` |
| `pytest -q` | 0 | 29 testes aprovados |
| `ruff check .` | 0 | All checks passed! |

## 6. Testes aprovados, falhos e não executados

- Aprovados: 29 (17 existentes do scaffold + 12 novos em `tests/test_fase0.py`)
- Falhos: 0
- Não executados: 0
- Os 12 novos testes cobrem funções puras (`calcular_estatisticas_duplicatas`, `calcular_extremos_numericos`, `detectar_anomalias_cronologia`, `medir_join_direto`) sem depender de `data/raw/`.

## 7. Contagens e grão por tabela

| Tabela | Linhas | Colunas | Grão esperado | Grão observado | Colunas obrigatórias OK? |
|--------|--------|---------|---------------|----------------|--------------------------|
| `olist_orders_dataset.csv` | 99.441 | 8 | um pedido | `order_id` único (0 duplicatas) | Sim |
| `olist_customers_dataset.csv` | 99.441 | 5 | um `customer_id` por pedido | `customer_id` único (0 duplicatas) | Sim |
| `olist_order_items_dataset.csv` | 112.650 | 7 | um item do pedido | `order_id + order_item_id` único (0 duplicatas) | Sim |
| `olist_order_payments_dataset.csv` | 103.886 | 5 | um pagamento do pedido | `order_id` se repete (não é chave única) | Sim |
| `olist_order_reviews_dataset.csv` | 104.719 | 7 | uma avaliação do pedido | `review_id` NÃO é único (814 duplicatas de linhas) | Sim |
| `olist_products_dataset.csv` | 32.951 | 9 | um produto | `product_id` único (0 duplicatas) | Sim |
| `olist_sellers_dataset.csv` | 3.095 | 4 | um vendedor | `seller_id` único (0 duplicatas) | Sim |
| `olist_geolocation_dataset.csv` | 1.000.163 | 5 | amostras por prefixo de CEP | prefixo CEP se repete (amostras múltiplas) | Sim |
| `product_category_name_translation.csv` | 71 | 2 | uma categoria | `product_category_name` único (0 duplicatas) | Sim |

**Extras relevantes (colunas não obrigatórias no contrato):**
- orders: `order_approved_at`, `order_delivered_carrier_date`
- items: `shipping_limit_date`
- payments: `payment_sequential`
- reviews: `review_comment_title`, `review_answer_timestamp`
- products: `product_name_lenght`, `product_description_lenght`, `product_photos_qty`, `product_weight_g`, `product_length_cm`, `product_height_cm`, `product_width_cm`

**IDs e prefixos postais tratados como texto** (preservando zeros à esquerda): `order_id`, `customer_id`, `customer_unique_id`, `customer_zip_code_prefix`, `order_item_id`, `product_id`, `seller_id`, `review_id`, `geolocation_zip_code_prefix`, `seller_zip_code_prefix`, `product_category_name`.

## 8. Qualidade: ausências, duplicatas, chaves, órfãos e datas inválidas

### Ausências por coluna (todas as colunas, contagem + percentual)

Veja `artifacts/fase0_auditoria.json`, campo `ausencias_por_coluna` de cada tabela. Destaques:
- `reviews.review_comment_message`: 58.247 ausências (58,70%) — texto vazio não é neutro
- `reviews.review_comment_title`: 87.656 ausências (88,34%)
- `orders.order_delivered_customer_date`: 2.965 ausências (2,98%)
- `orders.order_delivered_carrier_date`: 1.783 ausências (1,79%)
- `orders.order_approved_at`: 160 ausências (0,16%)
- `products.product_category_name`: 610 ausências (1,85%)
- `products.product_weight_g`, `product_length_cm`, `product_height_cm`, `product_width_cm`: 2 ausências cada (0,01%)
- Todas as colunas chave: 0 ausências

### Duplicatas — semântica detalhada (não classificar repetição esperada como erro)

| Chave | Linhas totais | Valores distintos | Linhas excedentes além da 1ª ocorrência | Chaves que se repetem |
|-------|--------------|-------------------|----------------------------------------|----------------------|
| `orders.order_id` | 99.441 | 99.441 | 0 | 0 |
| `customers.customer_id` | 99.441 | 99.441 | 0 | 0 |
| `order_items` (`order_id` + `order_item_id`) | 112.650 | 112.650 | 0 | 0 |
| `products.product_id` | 32.951 | 32.951 | 0 | 0 |
| `sellers.seller_id` | 3.095 | 3.095 | 0 | 0 |
| `product_category_name_translation.product_category_name` | 71 | 71 | 0 | 0 |
| `order_payments.order_id` | 103.886 | 99.440 | 4.446 | 2.961 |
| `order_reviews.review_id` | 104.719 | 98.410 | 814 | 789 |
| `geolocation.geolocation_zip_code_prefix` | 1.000.163 | 19.015 | 981.148 | 17.972 |

**Nota:** a repetição de `order_payments.order_id` (um pedido pode ter múltiplos registros de pagamento), `order_reviews.review_id` (mesmo review_id pode aparecer em mais de um pedido — 789 casos) e `geolocation.geolocation_zip_code_prefix` (amostras múltiplas por prefixo de CEP) é esperada pelo modelo de dados da Olist e não é tratada como erro.

### `customer_unique_id`
- 96.096 clientes únicos entre 99.441 linhas de `customers`
- 2.997 `customer_unique_id` mapeiam para mais de um `customer_id` (máximo 17 clientes por `customer_unique_id`)
- `customer_id` muda por pedido; `customer_unique_id` identifica a pessoa ao longo do tempo

### Órfãos (medidos nos dois sentidos)

| Relação | Órfãos |
|---------|--------|
| orders.customer_id sem customers | 0 |
| customers sem orders | 0 |
| items.order_id sem orders | 0 |
| orders sem items | 775 |
| items.product_id sem products | 0 |
| products nunca vendidos | 0 |
| items.seller_id sem sellers | 0 |
| sellers sem items | 0 |
| payments.order_id sem orders | 0 |
| orders sem payments | 1 |
| reviews.order_id sem orders | 0 |
| orders sem reviews | 768 |

### Pedidos sem itens, pagamento ou review — por status (sem expor IDs completos)

| Situação | Contagem | Distribuição por status (destaques) |
|----------|----------|-------------------------------------|
| Pedidos sem itens | 775 | unavailable 603, canceled 164, created 5, invoiced 2, shipped 1 |
| Pedidos sem pagamento | 1 | delivered 1 |
| Pedidos sem review | 768 | delivered 646, shipped 75, canceled 20, unavailable 14, processing 6, invoiced 5, created 2 |

### Prefixos postais sem geolocation — linhas e prefixos distintos

| Situação | Linhas | Prefixos distintos |
|----------|--------|-------------------|
| Prefixos de clientes sem geolocation | 278 linhas | 157 prefixos distintos |
| Prefixos de vendedores sem geolocation | 7 linhas | 7 prefixos distintos |

Geolocalização é aproximada por prefixo de CEP, não é endereço exato.

### Categorias de produto — tradução

| Situação | Quantidade | Exemplos |
|----------|-----------|----------|
| Categorias de produtos sem tradução | 2 | `pc_gamer`, `portateis_cozinha_e_preparadores_de_alimentos` |
| Traduções sem produto correspondente | 0 | — |

### Datas inválidas

| Campo | Inválidas |
|-------|-----------|
| `orders.order_purchase_timestamp` | 0 |
| `orders.order_delivered_customer_date` | 0 |
| `orders.order_estimated_delivery_date` | 0 |
| `reviews.review_creation_date` | 0 |

**Fuso horário:** desconhecido; não se assume UTC. Impacto: datas são tratadas como hora local não especificada; qualquer comparação de fuso entre sistemas é uma premissa não verificada.

### Valores extremos (sem apagar outliers)

| Coluna | Negativos | Zeros | Mínimo | Mediana | p99 | Máximo |
|--------|-----------|-------|--------|---------|-----|--------|
| `items.price` | 0 | 0 | 0,85 | 74,99 | 890,00 | 6735,00 |
| `items.freight_value` | 0 | 383 | 0,00 | 16,26 | 84,52 | 409,68 |
| `payments.payment_value` | 0 | 9 | 0,00 | 100,00 | 1039,92 | 13664,08 |

### Categorias observadas (contagens agregadas)

- **Status dos pedidos:** delivered 96.478, shipped 1.107, canceled 625, unavailable 609, invoiced 314, processing 301, created 5, approved 2
- **Tipo de pagamento:** credit_card 76.795, boleto 19.784, voucher 5.775, debit_card 1.529, not_defined 3
- **Avaliação (review_score):** 5: 57.328, 4: 19.142, 1: 11.424, 3: 8.179, 2: 3.151

## 9. Período, status e comparação de janelas

### Período coberto
- Compra mínima: 2016-09-04 21:15:19
- Compra máxima: 2018-10-17 17:30:18
- Pedidos com data inválida: 0
- Fuso horário: desconhecido (não se assume UTC)

### Pedidos por ano-mês (destaques)
- 2016-09: 4, 2016-10: 324, 2016-12: 1 (histórico anterior à janela principal)
- 2017-01: 800 até 2018-08: 6.512 (janela principal)
- 2018-09: 16, 2018-10: 4 (cauda posterior à janela principal)

### Janelas
| Janela | Pedidos |
|--------|---------|
| Janela completa | 99.441 |
| Janela principal (jan/2017–ago/2018, limites inclusivos) | 99.091 |
| Histórico anterior a jan/2017 | 329 |
| Cauda posterior a ago/2018 | 21 |

O histórico anterior a janeiro/2017 é preservado (não descartado). A cauda posterior a agosto/2018 também está presente.

### Status dos pedidos e participação
- delivered: 96.478 (97,02%)
- shipped: 1.107 (1,11%)
- canceled: 625 (0,63%)
- unavailable: 609 (0,61%)
- invoiced: 314 (0,32%)
- processing: 301 (0,30%)
- created: 5 (0,01%)
- approved: 2 (0,00%)

### Anomalias de cronologia (denominador = datas presentes, não corrigido silenciosamente)

| Anomalia | Denominador (datas presentes) | Anomalias |
|----------|------------------------------|-----------|
| Aprovação antes da compra | 99.281 | 0 |
| Envio ao transportador antes da aprovação | 97.644 | 1.359 |
| Entrega ao cliente antes da compra | 96.476 | 0 |
| Entrega ao cliente antes do envio ao transportador | 96.475 | 23 |
| Review antes da compra | 98.673 | 74 |
| Review antes da entrega ao cliente | 95.830 | 8.282 |

## 10. Recompra bruta com denominadores e limitações de censura

### Janela completa (todos os pedidos)
| Métrica | Valor |
|---------|-------|
| Denominador (clientes únicos com ≥ 1 pedido) | 96.096 |
| Clientes com recompra (≥ 2 pedidos) | 2.997 |
| Taxa bruta de recompra | 3,1188% |
| Distribuição: 1 pedido | 93.099 clientes |
| Distribuição: 2 pedidos | 2.745 clientes |
| Distribuição: 3+ pedidos | 252 clientes |
| Máximo de pedidos por cliente | 17 |

### Janela principal (jan/2017–ago/2018, limites inclusivos [2017-01-01, 2018-08-31])
| Métrica | Valor |
|---------|-------|
| Denominador (clientes únicos com ≥ 1 pedido na janela) | 95.773 |
| Clientes com recompra na janela | 2.975 |
| Taxa bruta de recompra | 3,1063% |

### Sensibilidade por definição de pedido
| Definição | Pedidos | Clientes únicos | Clientes com recompra | Taxa bruta |
|-----------|---------|-----------------|----------------------|------------|
| Todos os pedidos | 99.441 | 96.096 | 2.997 | 3,1188% |
| Somente delivered | 96.478 | 93.358 | 2.801 | 3,0003% |
| Não cancelados/indisponíveis | 98.207 | 94.990 | 2.888 | 3,0403% |

### Tempo entre primeira e segunda compra (quem recomprou)
| Métrica | Dias |
|---------|------|
| Clientes com segunda compra | 2.997 |
| Mediana | 27 |
| Q1 | 0 |
| Q3 | 123 |
| Mínimo | 0 |
| Máximo | 608 |
| Repetidores com segunda compra no mesmo dia | 927 |

Q1 = 0 porque 927 repetidores tiveram segunda compra no mesmo dia da primeira.

### Limitações da recompra bruta
- A recompra bruta mistura coortes com tempos de observação diferentes; **não substitui coortes com horizonte maduro**.
- Não é probabilidade de recompra em 90/180 dias nem prova de retenção causal.
- Clientes com primeira compra no fim da janela tiveram menos tempo para observar recompra (viés de censura); a taxa subestima o potencial de longo prazo.
- Clientes com histórico antes de jan/2017 podem virar prevalentes na janela principal; isso será tratado na Fase 1.
- Pagamento não é lucro; faturamento não é contribuição.

## 11. Cardinalidades e risco de join

| Métrica | Valor |
|---------|-------|
| Itens por pedido — mínimo | 1 |
| Itens por pedido — mediana | 1,0 |
| Itens por pedido — média | 1,14 |
| Itens por pedido — máximo | 21 |
| Pedidos com item | 98.666 |
| Pagamentos por pedido — mínimo | 1 |
| Pagamentos por pedido — mediana | 1,0 |
| Pagamentos por pedido — média | 1,04 |
| Pagamentos por pedido — máximo | 29 |
| Pedidos com pagamento | 99.440 |
| Reviews por pedido — mínimo | 1 |
| Reviews por pedido — mediana | 1,0 |
| Reviews por pedido — média | 1,01 |
| Reviews por pedido — máximo | 3 |
| Pedidos com review | 98.673 |

### Risco de join direto (número real de linhas, não fatores separados)

| Métrica | Valor |
|---------|-------|
| Linhas orders | 99.441 |
| Linhas order_items | 112.650 |
| Linhas order_payments | 103.886 |
| Orders com items e pagamentos | 98.665 |
| Linhas de join direto orders × items × payments | 117.601 |
| Expansão combinada sobre pedidos | 1,1826× |

A expansão combinada (1,1826×) não é obtida multiplicando os fatores separados (1,1328 × 1,0447), pois o join direto ocorre apenas sobre orders que possuem ambos.

**Regra obrigatória (verificada):** agregar itens e pagamentos por `order_id` ANTES de juntar com orders, para não multiplicar receita nem linhas. Isso já está implementado em `ficamais/dados.py` (`agregar_itens_por_pedido` e `agregar_pagamentos_por_pedido`).

## 12. Premissas, decisões e riscos

### Premissas
- Fonte oficial: Kaggle (olistbr/brazilian-ecommerce), licença CC BY-NC-SA 4.0.
- `customer_unique_id` identifica a pessoa; `customer_id` muda por pedido.
- IDs e prefixos postais são texto; zeros à esquerda preservados.
- Fuso horário das datas é desconhecido; não se assume UTC.
- Geolocalização é aproximada por prefixo de CEP, não endereço exato.
- Pagamento não é lucro; faturamento separado de contribuição.
- Recompra bruta não é probabilidade de recompra nem prova causal.

### Decisões tomadas
- Usar `customer_unique_id` como identificador de cliente, não `customer_id`.
- Agregar itens e pagamentos por `order_id` antes de qualquer join com orders.
- Tratar `review_comment_message` ausente (58,70%) como informação faltante, não como neutro.
- Não imputar, não corrigir silenciosamente duplicatas, órfãos, datas inválidas ou ausências; apenas medir e documentar.
- Não adicionar `kagglehub` como dependência do projeto.
- Manter CSVs brutos não versionados (ignorados pelo Git).

### Riscos para as próximas fases
- `review_id` não é único (814 duplicatas, 789 em pedidos diferentes): revisar antes de usar como chave de review.
- 775 pedidos sem itens e 1 pedido sem pagamento: podem afetar agregações de faturamento.
- 157 prefixos de clientes e 7 de vendedores sem geolocation: limitação para análise de distância.
- 2 categorias de produto sem tradução: impacto mínimo na recomendação de categoria.
- Recompra bruta (~3,1%) é baixa: modelos de recompra enfrentarão desbalanço severo.
- Fuso horário desconhecido: qualquer janela temporal precisa declarar essa premissa.
- A base não tem navegação, campanha randomizada nem custo/margem real: limitações para política de incentivo e uplift causal.

## 13. Critérios de aceite da Fase 0

| Critério | Status | Evidência |
|----------|--------|-----------|
| Contagens rastreáveis | Atendido | `scripts/preparar_dados.py` exit 0; `artifacts/fase0_auditoria.json` |
| Cardinalidades documentadas | Atendido | Seções 7 e 11 deste relatório |
| Licença verificada | Atendido | CC BY-NC-SA 4.0 (dados), MIT (código) |
| Relatório de qualidade reproduzível | Atendido | `scripts/auditar_fase0.py` + `artifacts/fase0_auditoria.json` |
| Hashes SHA-256 registrados | Atendido | `artifacts/run_manifest.json` (versão 3) |
| Grão de cada tabela confirmado | Atendido | Seção 7 |
| Órfãos e duplicatas inventariados | Atendido | Seção 8 |
| Período e janelas comparados | Atendido | Seção 9 |
| Recompra bruta com denominador | Atendido | Seção 10 |
| Regra de agregar antes de join | Atendido | Seção 11 + `ficamais/dados.py` |
| Testes para funções puras da auditoria | Atendido | `tests/test_fase0.py` (12 testes, sem depender de data/raw/) |

## 14. Pendências e próximo passo recomendado

**Pendências:**
- Nenhuma pendência bloqueante para a Fase 0. A fase está concluída.

**Próximo passo recomendado:**
- Apresentar este relatório ao Pedro para aprovação.
- Somente após aprovação explícita, avançar para a Fase 1 (preparação, coortes mensais, baselines RFM e Kaplan-Meier).
- Não criar repositório remoto, não fazer push, não publicar sem aprovação.

## 15. git status final e diff resumido

```
## main
?? artifacts/
?? reports/
?? scripts/auditar_fase0.py
?? tests/test_fase0.py
```

- Branch: `main` (sem alterações em arquivos rastreados do scaffold)
- Diff stat: vazio (nenhum arquivo modificado)
- Arquivos não rastreados: `artifacts/`, `reports/`, `scripts/auditar_fase0.py`, `tests/test_fase0.py`
- **Nenhum CSV bruto, segredo, token, senha ou dado pessoal bruto entrou no diff/status como arquivo versionável.**
- `data/raw/` está ignorado pelo Git (não versionado).
- Não foi realizado commit.

---
*Este relatório não contém segredos, credenciais, dados inventados nem resultados de modelo. Não houve commit nesta rodada. Fase 0 concluída; aguardando aprovação do Pedro antes da Fase 1.*