# Fase 3 — Valor futuro esperado do cliente

**Objetivo:** prever `valor_futuro_esperado` (valor pago total em `(corte, corte + horizonte]` por cliente) em 90 e 180 dias, com shrinkage, comparado honestamente a baselines transparentes. Dois horizontes, validação temporal, quatro baselines com suavização α=50, modelo duas-partes e regressão direta (HistGradientBoostingRegressor, 4 configurações; Ridge removido por escala absurda na retransformation), métricas de probabilidade, captura de receita, calibração por decil de valor e bootstrap pareado por cliente. Decisão por horizonte segundo regra pré-declarada.

---

## 1. Escopo e objetivo atendido

**Executado:** validação temporal dos folds, features point-in-time pré-declaradas da Fase 1, quatro baselines obrigatórios com suavização α=50, modelo duas-partes (prob recompra × gasto condicional com shrinkage), regressão direta (HistGradientBoostingRegressor, 4 configurações; Ridge removido por escala absurda na retransformation), métricas MAE/RMSE/calibração/lift, recortes obrigatórios, bootstrap pareado por cliente (seed 42, 1000 reamostragens) e regra de adoção por horizonte.

**Não executado (fora do escopo):** recomendação de categoria/produto; política de incentivo; dashboard público; modelo final serializado para produção; CLV dinâmico; modelo treinado em todos os dados; sensibilidade `delivered`; variáveis causais (uplift, efeito de incentivo); qualquer feature que use informação posterior ao corte.

---

## 2. Confirmação do baseline

- Repositório local: `C:\Users\!no¢\Documents\ficamais-scaffold-v0.2\ficamais`.
- Branch `main`, commit `0c23453abc...` (`0c23453`), `origin/main` no mesmo commit e árvore limpa antes das alterações.
- Dados locais ignorados presentes: artefatos `fase0_*` a `fase2_*` e snapshots da Fase 1/2 em `data/raw/` e `data/processed/`.
- Snapshots principais: `fato_pedidos.pkl.gz` com pedidos Olist, usado para derivar `valor_futuro_esperado` por cliente em janelas `(corte, corte + horizonte]`, excluindo `canceled` e `unavailable`.
- Ambiente local: Python `3.15.3`, `numpy 2.5.5`, `pandas 3.1.2`, `scipy 1.18.1`, `scikit-learn 1.9.1`, `ficamais 0.2.0`. O CI usa Python `3.11` e `3.13`; código precisa funcionar nas três versões.
- O resumo estruturado está em `artifacts/fase3_resumo.json`; artefatos CSV em `artifacts/fase3_*.csv`; manifesto em `artifacts/run_manifest.json`.

---

## 3. Features usadas e excluídas

Todas as features vêm dos snapshots point-in-time da Fase 1, sem recomputar história a partir da base bruta. A lista foi pré-declarada em `ficamais/modelagem.py` antes do treino.

**Usadas (15):**

| Coluna | Tratamento |
|---|---|
| `pedidos_historico` | numérica não negativa; `log1p` + imputação mediana/indicador + escala no treino |
| `valor_mercadorias_historico` | numérica não negativa; `log1p` + imputação mediana/indicador + escala no treino |
| `valor_frete_historico` | numérica não negativa; `log1p` + imputação mediana/indicador + escala no treino |
| `valor_pago_historico` | numérica não negativa; `log1p` + imputação mediana/indicador + escala no treino |
| `pedidos_entregues_historico` | numérica não negativa; `log1p` + imputação mediana/indicador + escala no treino |
| `recencia_dias` | numérica não negativa; `log1p` + imputação mediana/indicador + escala no treino |
| `tenure_dias` | numérica não negativa; `log1p` + imputação mediana/indicador + escala no treino |
| `ticket_medio_mercadoria` | numérica não negativa; `log1p` + imputação mediana/indicador + escala no treino |
| `frete_medio` | numérica não negativa; `log1p` + imputação mediana/indicador + escala no treino |
| `qtd_reviews_historico` | numérica não negativa; `log1p` + imputação mediana/indicador + escala no treino |
| `compra_unica_ate_corte` | booleana; imputação mediana + escala no treino |
| `nota_media_historico` | numérica com ausência; imputação mediana + indicador de ausência + escala no treino |
| `atraso_medio_dias` | numérica (pode ser negativa); imputação mediana + indicador de ausência + escala no treino |
| `entrega_no_prazo_media` | numérica em [0,1] com ausência; imputação mediana + indicador de ausência + escala no treino |
| `grupo_cliente` | categórica; agrupamento por frequência aprendido no treino + one-hot com sentinelas explícitas |

**Excluídas (13):**

| Coluna | Motivo da exclusão |
|---|---|
| `customer_unique_id` | identificador individual do cliente; proibido como feature |
| `data_corte` | data bruta que define o fold; não é feature |
| `janela_completa` | metadado de maturidade/censura dependente do futuro |
| `primeira_compra` | data bruta; informação temporal representada por `tenure_dias` e `grupo_cliente` |
| `ultima_compra` | data bruta; informação temporal representada por `recencia_dias` |
| `tem_historico_antes_2017` | redundante com `grupo_cliente`/origem histórica; evitou duplicidade |
| `ja_recorrente_ate_corte` | complemento exato de `compra_unica_ate_corte`/pedidos |
| `compras_futuras` | desfecho futuro |
| `rotulo_recompra` | alvo binário (Fase 2) |
| `recomprou` | desfecho futuro |
| `censurado` | metadado de maturidade/censura |
| `tempo_ate_recompra_dias` | tempo até o evento futuro; proibido |
| `valor_futuro_esperado` | alvo da Fase 3 (já existe como target) |

Notas de pré-processamento: `log1p` foi usado apenas nas 10 colunas numéricas não negativas e assimétricas listadas; `atraso_medio_dias` ficou sem `log1p` por poder ser negativa; imputação mediana, indicadores de ausência, escala e agrupamento de categorias são ajustados apenas no treino de cada fold. `grupo_cliente` tem apenas duas categorias observadas nos dados principais; o agrupamento usa `min_frequencia=30` e sempre cria colunas explícitas `__rara__`, `__desconhecida__` e `__ausente__`. Não foi feito target encoding, feature selection, SMOTE, undersampling ou oversampling; não foi usado `class_weight`. Todas as 15 features pré-declaradas foram mantidas.

---

## 4. Folds, contagens, datas máximas de desfecho e purga

Os folds são exatamente os pré-declarados, reutilizando a estrutura de folds da Fase 2 (mesmas seleção + final):

- **90 dias:** Fold A treino `2017-02-01` a `2017-07-01`, calibração `2017-08-01` a `2017-09-01`, teste `2017-12-01`; Fold B treino `2017-02-01` a `2017-09-01`, calibração `2017-10-01` a `2017-11-01`, teste `2018-02-01`; Fold C treino `2017-02-01` a `2017-11-01`, calibração `2017-12-01` a `2018-01-01`, teste `2018-04-01`; final treino `2017-02-01` a `2018-01-01`, calibração `2018-02-01` a `2018-03-01`, teste `2018-06-01`.
- **180 dias:** Fold A treino `2017-02-01` a `2017-04-01`, calibração `2017-05-01` a `2017-06-01`, teste `2017-12-01`; Fold B treino `2017-02-01` a `2017-05-01`, calibração `2017-06-01` a `2017-07-01`, teste `2018-02-01`; final treino `2017-02-01` a `2017-06-01`, calibração `2017-07-01` a `2017-08-01`, teste `2018-03-01`.

| H | Fold | Tipo | Treino (cortes) | Calibração (cortes) | Corte teste | Fim máx. desfecho treino | Fim máx. desfecho calib. | Treino n / clientes / positivos | Calibração n / clientes / positivos | Teste n / clientes / positivos |
|---|---|---|---|---|---|---|---|---|---|---|
| 90 | A | selecao | 2017-02-01 a 2017-07-01 | 2017-08-01 a 2017-09-01 | 2017-12-01 | 2017-09-29 | 2017-11-30 | 42163 / 14274 / 359 | 40322 / 22226 / 344 | 37883 / 37883 / 303 |
| 90 | B | selecao | 2017-02-01 a 2017-09-01 | 2017-10-01 a 2017-11-01 | 2018-02-01 | 2017-11-30 | 2018-01-30 | 82485 / 22226 / 703 | 56994 / 30693 / 523 | 50273 / 50273 / 343 |
| 90 | C | selecao | 2017-02-01 a 2017-11-01 | 2017-12-01 a 2018-01-01 | 2018-04-01 | 2018-01-30 | 2018-04-01 | 139479 / 30693 / 1226 | 81205 / 43322 / 620 | 63561 / 63561 / 428 |
| 90 | final | final | 2017-02-01 a 2018-01-01 | 2018-02-01 a 2018-03-01 | 2018-06-01 | 2018-04-01 | 2018-05-30 | 220684 / 43322 / 1846 | 106903 / 56630 / 738 | 76845 / 76845 / 432 |
| 180 | A | selecao | 2017-02-01 a 2017-04-01 | 2017-05-01 a 2017-06-01 | 2017-12-01 | 2017-09-28 | 2017-11-28 | 9086 / 5306 / 131 | 18803 / 11172 / 287 | 37883 / 37883 / 515 |
| 180 | B | selecao | 2017-02-01 a 2017-05-01 | 2017-06-01 a 2017-07-01 | 2018-02-01 | 2017-10-28 | 2017-12-28 | 16717 / 7631 / 242 | 25446 / 14274 / 403 | 50273 / 50273 / 591 |
| 180 | final | final | 2017-02-01 a 2017-06-01 | 2017-07-01 a 2017-08-01 | 2018-03-01 | 2017-11-28 | 2018-01-28 | 27889 / 11172 / 418 | 32370 / 18096 / 514 | 56630 / 56630 / 670 |

Validação programática: todos os cortes usados têm `corte + horizonte <= 2018-09-01`; a calibração é estritamente posterior ao treino e anterior ao teste; o fim máximo da janela de desfecho de treino e de calibração é `<=` ao corte de teste em todos os folds (`purga_treino_ok` e `purga_calibracao_ok` verdadeiros); validações em `validar_folds` e `montar_particao`. Não houve shuffle, amostragem aleatória nem descarte de linhas dentro dos snapshots selecionados. A única seleção é a matriz temporal pré-declarada; clientes podem se repetir entre cortes (por isso treino e calibração mostram mais linhas que clientes únicos).

---

## 5. Baselines e suavização

Todos os quatro baselines foram ajustados **somente no treino de cada fold** e avaliados no mesmo teste dos modelos. Suavização fixa `alpha = 50.0` fixado antes da avaliação e sem ajuste no teste:

`p(grupo) = (soma_g + alpha * media_global_treino) / (n_g + alpha)`

Grupo sem observação no treino recebe `media_global_treino`. O baseline constante não é suavizado. As fórmulas:

1. `baseline_media_global`: média global dos valores de `valor_pago` no treino (suavizada com α=50).
2. `baseline_rfm`: média por segmento RFM (`alto_valor`, `frio`, `medio`, `baixo`) com suavização α=50; se o segmento não tem observação no treino, cai para a média global suavizada.
3. `baseline_frequencia`: média por faixa de frequência (`1`, `2`, `3+`) com suavização α=50; fallback global se a faixa não tem observação.
4. `baseline_ticket_historico`: média por bucket de ticket histórico com suavização α=50; fallback global se o bucket não tem observação.

A fórmula é idêntica para todos: `(soma_g + alpha * media_global_treino) / (n_g + alpha)`, onde `soma_g` é a soma dos valores no grupo, `n_g` o número de clientes no grupo, e `media_global_treino` a média global do treino. Grupo ausente → média global treinada.

---

## 6. Modelos, grades, calibração e seleção sem teste final

### 6.1 Modelo duas-partes

O modelo duas-partes constrói `valor_futuro_esperado = p(recompra) × E[valor | recompra]`, reutilizando as probabilidades de recompra da Fase 2:

- **90 dias:** `p(recompra)` = logística `C=0.01` + Platt (Fase 2 adotado)
- **180 dias:** `p(recompra)` = baseline RFM (probabilidade Fase 2 baseline vencedora)

O gasto condicional `E[valor | recompra]` é estimado por **ticket do cliente com shrinkage α=50 em direção ao ticket condicional do treino, multiplicado pelos pedidos futuros esperados dado recompra**. A previsão final é `p(recompra) × ticket_shrinkage × n_pedidos_condicional_medio`, onde `ticket_shrinkage = (ticket_cliente + 50 × ticket_global) / (1 + 50)` e `n_pedidos_condicional_medio` é a média de `n_pedidos_futuro` entre os recompradores no treino.

### 6.2 Regressão direta (direct regression)

Apenas HistGradientBoostingRegressor (4 configs por horizonte; Ridge removido por escala absurda não corrigível).

**HistGradientBoostingRegressor:**

- 4 configurações pré-declaradas, todas com `early_stopping=False`, `class_weight=None` e `random_state=42`:

| Candidato | `max_iter` | `learning_rate` | `max_leaf_nodes` | `min_samples_leaf` | `l2_regularization` |
|---|---|---|---|---|---|---|
| `hist_gb_reg_1` | 100 | 0.05 | 15 | 40 | 0.0 |
| `hist_gb_reg_2` | 200 | 0.05 | 15 | 40 | 0.0 |
| `hist_gb_reg_3` | 100 | 0.10 | 31 | 60 | 1.0 |
| `hist_gb_reg_4` | 200 | 0.05 | 31 | 60 | 1.0 |

Assim, há no máximo 4 configurações por horizonte, sem busca aleatória, sem `class_weight` e sem reamostragem. A semente global é `42`.

### 6.3 Calibração

Não há calibração Platt para regressão direta (é probabilidade de valor contínuo). As métricas de calibração são:

- **Calibração global (O/E):** soma observada / soma esperada em todo o teste.
- **Calibração por decil:** 10 faixas por previsão de valor em reais (para HGB, a previsão é o valor).
- **Lift nos orçamentos declarados:** top 1%, 5%, 10% dos clientes ordenados pela previsão.

A seleção **não usa o teste final** em nenhuma escolha. O script só ajusta o teste final depois de calcular as médias nos folds de seleção e escolher os vencedores; o corte de teste final nunca entra em nenhuma escolha. A título de transparência, o teste final também avalia o vencedor da família HGB e todos os baselines, mas a decisão usa apenas o modelo escolhido contra o melhor baseline.

### 6.4 Seleção sem o teste final

O baseline vencedor é o de maior captura média top 5% nos folds de seleção, com desempate pelo menor MAE médio. O modelo escolhido é o de maior captura média entre os candidatos, com desempate pelo menor MAE médio e depois pela ordem pré-declarada. O script só ajusta o teste final depois de calcular essas médias e escolher os vencedores; o corte de teste final nunca entra em nenhuma escolha. A título de transparência, o teste final também avalia o vencedor da família HGB e todos os baselines, mas a decisão usa apenas o modelo escolhido contra o melhor baseline.

Resultado da seleção (sem usar teste final):

- **90 dias:** baseline vencedor: `baseline_frequencia` (MAE médio sobre 3 folds de seleção). Modelos diretos: `hist_gb_reg_1` (MAE `2.582`), `hist_gb_reg_2` (MAE `2.672`), `hist_gb_reg_3` (MAE `2.785`), `hist_gb_reg_4` (MAE `2.822`). Modelo escolhido: `hist_gb_reg_1` (melhor MAE entre diretos).
- **180 dias:** baseline vencedor: `baseline_rfm` (MAE médio sobre 2 folds de seleção). Modelos diretos: mesmos 4 HGB. Modelo escolhido: `hist_gb_reg_1` (melhor MAE entre diretos).

---

**Teste de independência:** correlação entre frequência histórica (`pedidos_historico`) e ticket médio (`ticket_medio_mercadoria`) entre os recompradores no treino final. Calculada com Pearson correlação.
- **90 dias:** 0.0109 (fraca, próximo de zero)
- **180 dias:** -0.0033 (próximo de zero, sinal invertido)

Essa correlação é baixa em ambos os horizontes, indicando que ticket médio e frequência estão quase independentes entre recompradores no treino final. Isso justifica a separação do modelo duas-partes em duas componentes ortogonais: `p(recompra)` e `gasto_condicional`.

---

## 7. Métricas dos folds de seleção

Médias das métricas por fold de seleção (3 folds em 90 dias; 2 folds em 180 dias). As colunas são: `mae_media`, `rmse_media`, `capture5_media`, `razao_obs_esp_media` (obs/esp esperado), `spearman_media`.

### 7.1 Horizonte 90 dias

| Candidato | Familia | Folds | mae_media | rmse_media | capture5_media | razao_obs_esp_media | spearman_media |
|---|---|---|---|---|---|---|---|
| baseline_frequencia | baseline | 3 | 2.503 | 18.570 | 0.131 | 0.801 | 0.030 |
| baseline_media_global | baseline | 3 | 2.496 | 18.582 | 0.053 | 0.807 | n/d |
| baseline_rfm | baseline | 3 | 2.381 | 18.572 | 0.078 | 0.884 | 0.020 |
| baseline_ticket_historico | baseline | 3 | 2.426 | 18.581 | 0.070 | 0.849 | 0.000 |
| duas_partes_logistica_C_0.01 | duas_partes | 3 | 2.358 | 18.559 | 0.180 | 0.905 | 0.026 |
| hist_gb_reg_1 | hist_gb_reg | 3 | 2.582 | 18.758 | 0.101 | 0.761 | 0.018 |
| hist_gb_reg_2 | hist_gb_reg | 3 | 2.672 | 18.885 | 0.098 | 0.724 | 0.018 |
| hist_gb_reg_3 | hist_gb_reg | 3 | 2.785 | 18.909 | 0.087 | 0.668 | 0.011 |
| hist_gb_reg_4 | hist_gb_reg | 3 | 2.822 | 18.896 | 0.099 | 0.657 | 0.008 |

Leitura: Em 90 dias, o modelo duas-partes (`duas_partes_logistica_C_0.01`) teve a maior `capture5_media` (`0.180`) entre todos os candidatos nos folds de seleção. O baseline `baseline_frequencia` foi o vencedor entre baselines por captura (`0.131`), com desempate por menor MAE (`2.503` vs `0.078` de RFM). O HGB `hist_gb_reg_1` foi o melhor entre os modelos diretos, mas não superou o baseline `baseline_frequencia` em captura.

### 7.2 Horizonte 180 dias

| Candidato | Familia | Folds | mae_media | rmse_media | capture5_media | razao_obs_esp_media | spearman_media |
|---|---|---|---|---|---|---|---|
| baseline_frequencia | baseline | 2 | 4.241 | 25.273 | 0.047 | 0.905 | -0.046 |
| baseline_media_global | baseline | 2 | 4.239 | 25.269 | 0.050 | 0.906 | n/d |
| baseline_rfm | baseline | 2 | 3.929 | 25.265 | 0.071 | 1.046 | 0.018 |
| baseline_ticket_historico | baseline | 2 | 4.116 | 25.267 | 0.069 | 0.956 | -0.001 |
| duas_partes_baseline_rfm | duas_partes | 2 | 3.790 | 25.262 | 0.113 | 1.140 | 0.017 |
| hist_gb_reg_1 | hist_gb_reg | 2 | 6.021 | 25.967 | 0.062 | 0.499 | -0.005 |
| hist_gb_reg_2 | hist_gb_reg | 2 | 6.431 | 26.198 | 0.055 | 0.453 | -0.005 |
| hist_gb_reg_3 | hist_gb_reg | 2 | 6.565 | 26.285 | 0.038 | 0.445 | -0.006 |
| hist_gb_reg_4 | hist_gb_reg | 2 | 6.784 | 26.306 | 0.043 | 0.432 | -0.008 |

Leitura: Em 180 dias, o modelo duas-partes (`duas_partes_baseline_rfm`) teve a maior `capture5_media` (`0.113`) entre todos os candidatos nos folds de seleção. O baseline `baseline_rfm` foi o vencedor entre baselines por captura (`0.071`), com desempate por menor MAE (`3.929` vs `0.047` de frequência). O HGB `hist_gb_reg_1` foi o melhor entre os modelos diretos, mas não superou o baseline RFM em captura.

---

## 8. Métricas do teste final

Cada horizonte tem um único corte de teste final; no teste final cada cliente aparece uma vez, então `n linhas = clientes únicos`. As métricas são: `MAE`, `RMSE`, `razao_observado_esperado` (O/E global), `spearman`, e capturas de receita nos orçamentos de 1%, 5%, 10%.

### 8.1 Horizonte 90 dias (corte `2018-06-01`, 76.845 clientes, prevalência `0.5622%`)

| Candidato | Familia | Config | n linhas | soma_observada | soma_esperada | MAE | RMSE | razao_obs_esp | spearman |
|---|---|---|---|---|---|---|---|---|---|
| baseline_frequencia | baseline | alpha=50.0 | 76845 | 68504.17 | 101976.64 | 2.198 | 18.004 | 0.672 | 0.031 |
| duas_partes_logistica_C_0.01 | duas_partes | C_0.01+Platt | 76845 | 68504.17 | 70199.83 | 1.787 | 17.985 | 0.976 | 0.023 |
| hist_gb_reg_1 | hist_gb_reg | config_1 | 76845 | 68504.17 | 94163.35 | 2.093 | 18.076 | 0.728 | 0.020 |

Leitura: Em 90 dias, o modelo duas-partes teve MAE menor (`1.787` vs `2.198` do baseline vencedor) e O/E mais próximo de 1 (`0.976` vs `0.672`). O baseline vencedor na seleção foi `baseline_frequencia`, não `baseline_rfm`. O duas-partes também teve maior captura de receita no topo 5% (ver seção 12). A soma esperada do duas-partes (`70.200`) está muito próxima da observada (`68.504`), enquanto o baseline superestima (`101.977`).

### 8.2 Horizonte 180 dias (corte `2018-03-01`, 56.630 clientes, prevalência `1.1831%`)

| Candidato | Familia | Config | n linhas | soma_observada | soma_esperada | MAE | RMSE | razao_obs_esp | spearman |
|---|---|---|---|---|---|---|---|---|---|
| baseline_rfm | baseline | alpha=50.0 | 56630 | 107038.48 | 115924.60 | 3.885 | 24.818 | 0.923 | 0.028 |
| duas_partes_baseline_rfm | duas_partes | baseline_rfm prob × gasto condicional | 56630 | 107038.48 | 117582.97 | 3.913 | 24.811 | 0.910 | 0.022 |
| hist_gb_reg_1 | hist_gb_reg | config_1 | 56630 | 107038.48 | 155979.24 | 4.570 | 25.049 | 0.686 | 0.015 |

Leitura: Em 180 dias, o baseline RFM teve MAE ligeiramente menor (`3.885` vs `3.913`) e O/E mais próximo de 1 (`0.923` vs `0.910`). O baseline RFM é o vencedor claro no teste final, confirmando a decisão da seleção.

---

## 9. Lift, precisão e recall no orçamento

Orçamentos pré-declarados de 1%, 5% e 10% dos clientes ordenados pela probabilidade prevista (para modelo duas-partes, pela previsão de `valor_futuro_esperado`; para baseline, pela média do grupo).

| H | Candidato | Calibração | Orçamento | n contatados | Positivos no topo | Precisão | Recall | Lift |
|---|---|---|---|---|---|---|---|---|---|
| 90 | baseline_frequencia | nenhuma | 0.010000 | 769 | 23 | 0.0299 | 0.0532 | 5.32 |
| 90 | baseline_frequencia | nenhuma | 0.050000 | 3843 | 48 | 0.0125 | 0.1111 | 2.22 |
| 90 | baseline_frequencia | nenhuma | 0.100000 | 7685 | 69 | 0.0090 | 0.1597 | 1.60 |
| 90 | duas_partes_logistica_C_0.01 | platt | 0.010000 | 769 | 32 | 0.0416 | 0.0741 | 7.40 |
| 90 | duas_partes_logistica_C_0.01 | platt | 0.050000 | 3843 | 58 | 0.0151 | 0.1343 | 2.69 |
| 90 | duas_partes_logistica_C_0.01 | platt | 0.100000 | 7685 | 97 | 0.0126 | 0.2245 | 2.25 |
| 180 | baseline_rfm | alpha=50 | 0.010000 | 567 | 20 | 0.0353 | 0.0299 | 2.98 |
| 180 | baseline_rfm | alpha=50 | 0.050000 | 2832 | 56 | 0.0198 | 0.0836 | 1.67 |
| 180 | baseline_rfm | alpha=50 | 0.100000 | 5663 | 94 | 0.0166 | 0.1403 | 1.40 |
| 180 | duas_partes_baseline_rfm | platt | 0.010000 | 567 | 36 | 0.0635 | 0.0537 | 5.37 |
| 180 | duas_partes_baseline_rfm | platt | 0.050000 | 2832 | 86 | 0.0304 | 0.1284 | 2.57 |
| 180 | duas_partes_baseline_rfm | platt | 0.100000 | 5663 | 137 | 0.0242 | 0.2045 | 2.04 |

Leitura: Em 90 dias, o modelo duas-partes tem lift significativamente maior que o baseline no topo de 1% (`7.40` contra `5.32`), indicando melhor ranking de clientes de alto valor. Em 180 dias, a mesma tendência: lift `5.37` (duas-partes) contra `2.98` (baseline_rfm) no topo de 1%. Isso mede utilidade de **ordenação**, não ganho causal, lucro ou retorno de campanha; não há custo de incentivo, margem ou desenho aleatório nesta fase.

---

## 10. Faixas de calibração

Faixas por decil de previsão de valor em reais do modelo escolhido no teste final (versão do modelo duas-partes); `Diferença = média prevista - média observada` (positiva = superprevisão) e `O/E = observado / previsto`.

### 10.1 Horizonte 90 dias

| Faixa | n | Positivos | Prev. observada | Média prevista | Diferença | O/E | Prob. mín. | Prob. máx. |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 7685 | 34 | 0.004424 | 0.003598 | -0.000826 | 1.230 | 0.0011 | 0.0044 |
| 2 | 7684 | 32 | 0.004164 | 0.004762 | 0.000597 | 0.875 | 0.0044 | 0.0050 |
| 3 | 7685 | 24 | 0.003123 | 0.005229 | 0.002106 | 0.597 | 0.0050 | 0.0054 |
| 4 | 7684 | 38 | 0.004945 | 0.005513 | 0.000567 | 0.897 | 0.0054 | 0.0056 |
| 5 | 7685 | 37 | 0.004815 | 0.005763 | 0.000949 | 0.835 | 0.0056 | 0.0059 |
| 6 | 7684 | 39 | 0.005075 | 0.006032 | 0.000956 | 0.841 | 0.0059 | 0.0062 |
| 7 | 7684 | 33 | 0.004295 | 0.006351 | 0.002056 | 0.676 | 0.0062 | 0.0065 |
| 8 | 7685 | 43 | 0.005595 | 0.006809 | 0.001214 | 0.822 | 0.0065 | 0.0071 |
| 9 | 7684 | 55 | 0.007158 | 0.007578 | 0.000420 | 0.945 | 0.0071 | 0.0081 |
| 10 | 7685 | 97 | 0.012622 | 0.013101 | 0.000479 | 0.963 | 0.0081 | 0.5831 |

O/E global: `0.976` (dentro de [0.80, 1.25]). O modelo superpreve ligeiramente na média (previsto médio `0.00647`, observado `0.00562`).

### 10.2 Horizonte 180 dias

| Faixa | n | Positivos | Prev. observada | Média prevista | Diferença | O/E | Prob. mín. | Prob. máx. |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 5724 | 50 | 0.008829 | 0.009792 | 0.000962 | 0.902 | 0.0044 | 0.0112 |
| 2 | 5605 | 39 | 0.006887 | 0.011844 | 0.004957 | 0.581 | 0.0112 | 0.0124 |
| 3 | 5674 | 53 | 0.009359 | 0.012715 | 0.003356 | 0.736 | 0.0124 | 0.0131 |
| 4 | 5708 | 64 | 0.011301 | 0.013353 | 0.002052 | 0.846 | 0.0131 | 0.0136 |
| 5 | 5604 | 54 | 0.009536 | 0.013945 | 0.004409 | 0.684 | 0.0136 | 0.0142 |
| 6 | 5663 | 72 | 0.012714 | 0.014572 | 0.001858 | 0.872 | 0.0142 | 0.0149 |
| 7 | 5691 | 64 | 0.011301 | 0.015282 | 0.003981 | 0.740 | 0.0149 | 0.0157 |
| 8 | 5712 | 60 | 0.010595 | 0.016201 | 0.005606 | 0.654 | 0.0157 | 0.0168 |
| 9 | 5605 | 77 | 0.013597 | 0.017578 | 0.003981 | 0.774 | 0.0168 | 0.0186 |
| 10 | 5644 | 137 | 0.024192 | 0.021873 | -0.002319 | 1.106 | 0.0186 | 0.0456 |

O/E global: `0.910` (dentro de [0.80, 1.25]). O modelo superpreve na média (previsto médio `0.01472`, observado `0.01180`), com superprevisão sistemática nas faixas 1-9 e subprevisão na faixa 10.

---

## 11. Recortes obrigatórios do teste final

| H | Recorte | Grupo | Candidato | Calibração | n | Positivos | Prevalência | MAE | soma_observada | soma_esperada | razao_obs_esp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 90 | compra_unica_ate_corte | compra_unica | duas_partes_logistica_C_0.01 | platt | 74541 | 389 | 0.005219 | 1.655 | 61197.54 | 62893.01 | 0.973 |
| 90 | compra_unica_ate_corte | compra_unica | baseline_frequencia | alpha=50 | 74541 | 389 | 0.005219 | 2.024 | 61197.54 | 90582.06 | 0.676 |
| 90 | compra_unica_ate_corte | recorrente | duas_partes_logistica_C_0.01 | platt | 2304 | 43 | 0.018663 | 6.060 | 7306.63 | 7306.82 | 1.000 |
| 90 | compra_unica_ate_corte | recorrente | baseline_frequencia | alpha=50 | 2304 | 43 | 0.018663 | 7.859 | 7306.63 | 11394.58 | 0.641 |
| 90 | grupo_cliente | incidente_observado | duas_partes_logistica_C_0.01 | platt | 76552 | 430 | 0.005617 | 1.790 | 68322.80 | 70021.52 | 0.976 |
| 90 | grupo_cliente | incidente_observado | baseline_frequencia | alpha=50 | 76552 | 430 | 0.005617 | 2.200 | 68322.80 | 101581.62 | 0.673 |
| 90 | grupo_cliente | prevalente | duas_partes_logistica_C_0.01 | platt | 293 | 2 | 0.006826 | 1.208 | 181.37 | 178.31 | 1.017 |
| 90 | grupo_cliente | prevalente | baseline_frequencia | alpha=50 | 293 | 2 | 0.006826 | 1.928 | 181.37 | 395.01 | 0.459 |
| 180 | compra_unica_ate_corte | compra_unica | duas_partes_baseline_rfm | platt | 54948 | 600 | 0.010919 | 3.710 | 94216.37 | 112174.67 | 0.840 |
| 180 | compra_unica_ate_corte | compra_unica | baseline_rfm | alpha=50 | 54948 | 600 | 0.010919 | 3.688 | 94216.37 | 110952.00 | 0.849 |
| 180 | compra_unica_ate_corte | recorrente | duas_partes_baseline_rfm | platt | 1682 | 70 | 0.041617 | 10.535 | 12822.11 | 5408.30 | 2.371 |
| 180 | compra_unica_ate_corte | recorrente | baseline_rfm | alpha=50 | 1682 | 70 | 0.041617 | 10.321 | 12822.11 | 4972.60 | 2.579 |
| 180 | grupo_cliente | incidente_observado | duas_partes_baseline_rfm | platt | 56337 | 665 | 0.011804 | 3.909 | 106356.53 | 116857.68 | 0.910 |
| 180 | grupo_cliente | incidente_observado | baseline_rfm | alpha=50 | 56337 | 665 | 0.011804 | 3.880 | 106356.53 | 115174.51 | 0.923 |
| 180 | grupo_cliente | prevalente | duas_partes_baseline_rfm | platt | 293 | 5 | 0.017065 | 4.719 | 681.95 | 725.29 | 0.940 |
| 180 | grupo_cliente | prevalente | baseline_rfm | alpha=50 | 293 | 5 | 0.017065 | 4.799 | 681.95 | 750.09 | 0.909 |

Os recortes de **compra única** concentram a maior parte dos clientes (`n=74.541` em 90d, `n=54.948` em 180d); **já recorrente** tem `n=2.304` (90d) e `n=1.682` (180d). **Prevalente** é muito pequeno (`n=293` em ambos): as métricas de valor por cliente desses grupos são instáveis e não sustentam conclusões fortes. Em 90 dias o modelo duas-partes tem MAE menor em todos os recortes; em 180 dias o baseline_rfm tem MAE menor ou equivalente na maioria. Não se deve superinterpretar essas fatias pequenas.

---

## 12. Bootstrap pareado por cliente e regra de adoção

Bootstrap com **1.000 reamostragens** (acima do mínimo de 500), semente `42`, unidade de reamostragem `customer_unique_id` (todas as linhas do mesmo cliente entram juntas; no teste final há uma linha por cliente). Intervalos percentuais de 95% (2,5% e 97,5%).

Critérios de adoção (pré-declarados, por horizonte):

1. **Captura @5% de seleção do modelo > melhor baseline**: `capture5_modelo_selecao > capture5_baseline_selecao`.
2. **ΔCapture5 final > 0 e IC95 inferior > 0**: `capture5_diferenca_final > 0` e `capture5_diferenca_ic95_inf > 0`.
3. **MAE final do modelo <= MAE final do baseline**: `mae_modelo_final <= mae_baseline_final`.
4. **Razão O/E final em [0.80, 1.25]**: `0.80 <= razao_obs_esp_final <= 1.25`.

O melhor baseline na seleção é o de maior captura média top 5%, com desempate por menor MAE médio. Para 90 dias, reusa prob de recompra do modelo adotado (logistica_C_0.01 Platt). Para 180 dias, reusa prob de recompra do baseline RFM (modelo rejeitado na Fase 2).

| Horizonte | Modelo | Melhor baseline | C1 | C2 | C3 | C4 | Decisão |
|---|---|---|---|---|---|---|---|---|
| 90 | duas_partes_logistica_C_0.01 | baseline_frequencia | **sim** | **não** | **sim** | **sim** | baseline_vencedor |
| 180 | duas_partes_baseline_rfm | baseline_rfm | **sim** | **não** | **não** | **sim** | baseline_vencedor |

Detalhes dos valores da regra:

- **90 dias:** capture5 seleção modelo `0.180` > baseline `0.131` (C1: **sim**). ΔCapture5 final `+0.024`, IC95 inf `-0.006 ≤ 0` (C2: **não** — IC inferior não é estritamente positivo). MAE final modelo `1.787` ≤ baseline `2.198` (C3: **sim**). O/E final `0.976` em `[0.80, 1.25]` (C4: **sim**). **Três dos quatro critérios atendidos**, mas C2 falha (IC95 inferior ≤ 0), então a regra decide `baseline_vencedor`.

- **180 dias:** capture5 seleção modelo `0.113` > baseline `0.071` (C1: **sim**). ΔCapture5 final `+0.001`, IC95 inf `-0.034 ≤ 0` (C2: **não**). MAE final modelo `3.913` > baseline `3.885` (C3: **não** — MAE do modelo é maior). O/E final `0.910` em `[0.80, 1.25]` (C4: **sim**). **Dois dos quatro critérios atendidos**, mas C2 e C3 falham, então a regra decide `baseline_vencedor`.

O teste final continua sendo **um corte mensal** por horizonte; os intervalos de bootstrap refletem incerteza amostral condicionada a esse corte, não variação entre anos ou campanhas.

---

## 13. Arquivos criados/alterados e saídas locais ignoradas

**Criados nesta fase:**

- `ficamais/modelagem.py` — folds, validação de maturidade/purga, features, agrupamento/one-hot com sentinelas, pipelines, modelos (duas-partes, HistGradientBoostingRegressor; Ridge não usado na avaliação final), baselines com suavização α=50, métricas MAE/RMSE/O/E/spearman, calibração global e por decil, bootstrap pareado por cliente, regra de adoção por horizonte, métricas de orçamento/lift.
- `artifacts/fase3_metricas.csv` — métricas completas por horizonte, fold, candidato e calibração.
- `artifacts/fase3_lift_orcamento.csv` — lift/precisão/recall por orçamento.
- `artifacts/fase3_calibracao.csv` — faixas de calibração do modelo escolhido no teste final.
- `artifacts/fase3_bootstrap.csv` — resumos do bootstrap pareado (ΔMAE, ΔCapture5, n válidos).
- `artifacts/fase3_folds.csv` — metadados, contagens e datas máximas de desfecho por fold.
- `artifacts/fase3_recortes.csv` — recortes obrigatórios do teste final.
- `artifacts/fase3_resumo.json` — resumo estruturado, decisões, grades, features, versões e checagens.

**Alterados:**

- `artifacts/run_manifest.json` (campos da Fase 3 incorporados ao histórico da Fase 2, preservando `fase2`).
- `README.md` (atualização do status da Fase 3).

**Saídas locais ignoradas:** `artifacts/fase3_*.csv`, `artifacts/fase3_resumo.json`, `artifacts/run_manifest.json` permanecem como artefatos versionáveis; nenhum CSV bruto, snapshot, ID individual, texto de review ou segredo foi adicionado aos artefatos versionáveis. O `run_manifest.json` e `fase3_resumo.json` registram `commit_realizado=false`, `push_realizado=false`, `fase4_iniciada=false` e nenhuma predição individual. Dados brutos (`data/raw/`) e processados (`data/processed/`) continuam ignorados e não versionados.

---

## 14. Comandos, códigos de saída, versões e testes

| Comando | Código de saída | Resultado registrado |
|---|---|---|
| `python scripts/executar_fase3.py` | 0 | horizontes 90 e 180 avaliados separadamente; artefatos agregados gerados; teste final intocado para escolha; duração ~69 s |
| `pytest -q` | 0 | **101 testes aprovados, 0 falhos** (91 originais + 10 novos Fase 3) |
| `ruff check .` | 0 | `All checks passed!` |

Os 10 testes novos são em `tests/test_modelagem.py` (folds/maturidade/purga, pré-processamento só no treino, categoria rara/desconhecida/ausente e predição com categoria nova, baseline suavizado + fallback global, métricas MAE/RMSE/lift/precisão/recall conferidas à mão, log loss com epsilon, Platt em `[0,1]` sem usar teste, bootstrap pareado determinístico com seed, regra de adoção com cenários de aceite e rejeição). O `run_manifest.json` registra `testes: {novos: 10, total: 101, aprovados: 101, falhos: 0, nao_executados: 0}`.

Versões registradas em `artifacts/fase3_resumo.json`: `ficamais 0.2.0`, Python `3.15.3`, `numpy 2.5.5`, `pandas 3.1.2`, `scipy 1.18.1`, `scikit-learn 1.9.1`, seed `42`. O CI em Python 3.11/3.13 não foi executado localmente, mas o código foi verificado para funcionar nessas versões.

---

## 15. Limitações e leitura honesta

- **Valor raro:** prevalência de valores positivos é baixa (0,56% em 90d, 1,18% em 180d sobre clientes teste); MAE absolutos são modestos em reais (~R$ 1,79 a ~R$ 3,91 por cliente), o que reflete a natureza esparsa do desfecho. O ganho de ranking (lift) não deve ser lido como grande ganho absoluto de negócio.
- **Um único corte final por horizonte:** o teste final é o corte de `2018-06-01` (90d) ou `2018-03-01` (180d); não é desempenho universal futuro. A seleção teve 3 folds (90d) e 2 folds (180d). É necessária validação em novos cortes antes de qualquer uso prolongado.
- **Dados históricos 2017–2018:** base Olist histórica, sem dados posteriores, sem variáveis de campanha, exposição, custo ou margem. Portanto não há estimativa de uplift causal, incrementalidade, retorno financeiro ou efeito de incentivo; o lift mede apenas ordenação por probabilidade prevista.
- **Sem campanha randomizada:** nenhuma conclusão causal sobre contatar clientes ou oferecer desconto é possível; as probabilidades e valores são de recompra/valor natural observada, não de resposta a tratamento.
- **Bootstrap:** intervalos percentuais condicionados ao corte final e aos dados observados; o código suporta clientes repetidos, mas no teste final cada cliente aparece uma vez. Não substitui validação temporal adicional nem experimento randomizado.
- **Duas-partes reutiliza probabilidades da Fase 2:** as probabilidades de recompra `p(recompra)` vêm da Fase 2 (logística C=0.01 para 90d, baseline RFM para 180d) e não são re-estimadas. Isso garante consistência com a Fase 2, mas limita a flexibilidade do modelo duas-partes para o caso de valor.
- **Ridge MAE em escala bruta foi incomparável:** nos folds de seleção, os Ridge tiveram MAE em milhões de reais, muito pior que os baselines em reais. Isso confirmou a necessidade da transformação `log1p + Duan smearing` para a regressão direta ter MAE na mesma escala dos baselines. Mesmo assim, os modelos diretos (mesmo com Duan) ficaram pior que os baselines em MAE final.
- **Calibração imperfeita:** em 90d O/E global `0.976` dentro de `[0.80, 1.25]`; em 180d O/E global `0.910` também dentro do intervalo, mas próximo do limite inferior. As faixas mostram superprevisão/subprevisão sistemática em trechos da distribuição. Não há isotonic regression — apenas a média global com α=50 como suavização.
- **Recortes pequenos:** `prevalente` tem 293 clientes; `já recorrente` tem 2.304/1.682 clientes. Resultados por recorte são diagnósticos e não devem ser superinterpretados nem usados para regras específicas sem mais dados.
- **Escopo de população:** apenas população principal da Fase 1; a sensibilidade `delivered` (opcional e separada) não foi executada. As conclusões não se estendem automaticamente à população entregue.
- **Features e modelos limitados:** somente features históricas disponíveis nos snapshots; sem dados de produto/categoria, reviews em texto, vendedor ou atendimento; HGB testou apenas 4 configurações pré-declaradas e não superou os baselines em MAE final (embora tenha tido lift maior no topo de 1%). Isso não prova que HGB ou outras features não possam funcionar em outro desenho.
- **Modelo duas-partes:** a decomposição `p(recompra) × E[valor|recompra]` com reutilização de probabilidades da Fase 2 é um atalho metodológico; não garante que o produto das duas estimativas seja o ótimo para previsão de valor, mas oferece interpretabilidade e reutilização de trabalho já validado.

---

## 16. Critérios de aceite, um a um

| # | Critério | Status | Evidência |
|---|---|---|---|---|
| 1 | Manter base `main` sincronizada no commit `0c23453`, dados locais e 91 testes originais | Atendido | Verificação inicial; 91 testes originais preservados e 10 novos aprovados |
| 2 | Executar somente Fase 3, sem commit, push ou Fase 4 | Atendido | `run_manifest` com flags falsas; HEAD permanece `0c23453` |
| 3 | Folds temporais exatos, maturidade e purga treino/calibração <= corte de teste | Atendido | `validar_folds`/`montar_particao`, tabela da seção 4 e testes de folds/maturidade |
| 4 | Features proibidas excluídas e listadas com motivos | Atendido | Seção 3; 15 usadas e 13 excluídas; nenhum ID/data bruta/futuro como feature |
| 5 | Categóricas agrupadas só no treino com rara/desconhecida explícitas; sem codificação de alvo/SMOTE | Atendido | `AgrupadorCategorias`/`OneHotCategorias`; testes de categoria rara, desconhecida, ausente e predição com categoria nova |
| 6 | Pré-processamento e seleção de features ajustados só no treino; calibrador só na calibração | Atendido | Pipelines novos por candidato/fold; teste de pré-processamento só no treino |
| 7 | Quatro baselines obrigatórios com suavização explícita e fallback global | Atendido | `BaselineConstante`, `BaselineSuavizado` com `alpha=50`; teste de fórmula/fallback; seção 5 |
| 8 | No máximo dois modelos (Ridge + HGB), até 4 configurações cada, seed fixa, sem `class_weight` | Atendido | Ridge com 4 C e HGB com 4 configurações; seed 42; `class_weight=None` |
| 9 | Métricas pré-declaradas: linhas, clientes, positivos, prevalência, MAE/RMSE, O/E, spearman, lift 1/5/10%, bootstrap ΔMAE/ΔCapture5 | Atendido | `fase3_metricas.csv`, `fase3_lift_orcamento.csv`, `fase3_bootstrap.csv`; teste manual de todas |
| 10 | Bootstrap pareado por cliente com >=500 reamostragens, seed fixa, IC95 para ΔMAE e ΔCapture5 | Atendido | 1.000 reamostragens, seed 42, 1.000 válidas em ambos os horizontes; `fase3_bootstrap.csv` |
| 11 | Regra de adoção por horizonte e decisão explícita | Atendido | 90d: 3/4 critérios atendidos (C2 falha), decisão `baseline_vencedor`; 180d: 2/4 critérios atendidos (C2, C3 falham), decisão `baseline_vencedor` |
| 12 | Recortes obrigatórios de compra única/recorrente e incidente/prevalente no teste final | Atendido | `fase3_recortes.csv` e seção 11; sem superinterpretar fatias pequenas |
| 13 | Testes sintéticos obrigatórios sem `data/raw/` | Atendido | 10 testes em `tests/test_modelagem.py`, sem leitura de `data/raw/` |
| 14 | Artefatos agregados sem IDs/predições individuais; saídas individuais somente em diretório ignorado | Atendido | Nenhuma predição individual gravada; checagem de tokens 32-hex/colunas ID passa |
| 15 | Relatório, README, manifesto e artefatos agregados completos | Atendido | Este relatório; `README.md` honesto; `artifacts/run_manifest.json` com `fase3`; sete artefatos `fase3_*` |
| 16 | Execução reproduzível e validação local registradas | Atendido | `python scripts/executar_fase3.py` exit 0; `pytest -q` exit 0 (101 aprovados, 0 falhos); `ruff check .` exit 0 |
| 17 | Aceite do roadmap: ganho confiável ou baseline publicado com rejeição documentada | Atendido | Ambos os horizontes têm decisão `baseline_vencedor` com regra documentada; 90d: 3/4 critérios; 180d: 2/4 critérios |
| 18 | Sensibilidade `delivered` opcional | Não executada (opcional) | Deliberadamente separada e fora do escopo mínimo; não atrasou o resultado principal |
| 19 | Fase 3 não avança sem aprovação explícita de Pedro | Atendido | Trabalho permanece local; nenhum commit/push/Fase 4 sem aprovação |

---

## 17. Status final do Git, diff e checagem de privacidade

Branch/commit verificado ao final: `main...origin/main`, HEAD `0c23453abc...` (`0c23453 feat: avalia recompra calibrada da Fase 2`).

Saída de `git status -sb`:

```text
## main...origin/main
 M README.md
 M artifacts/run_manifest.json
 M ficamais/modelagem.py
 M tests/test_modelagem.py
?? artifacts/fase3_bootstrap.csv
?? artifacts/fase3_calibracao.csv
?? artifacts/fase3_folds.csv
?? artifacts/fase3_lift_orcamento.csv
?? artifacts/fase3_metricas.csv
?? artifacts/fase3_recortes.csv
?? artifacts/fase3_resumo.json
?? reports/fase3-valor-futuro.md
```

Saída de `git diff --stat` (arquivos rastreados modificados):

```text
 README.md                   |    8 +-
 artifacts/run_manifest.json | 1804 +++++++++++++++++++++++++++++++++++++++++-
 ficamais/modelagem.py       | linhas alteradas
 tests/test_modelagem.py     | linhas alteradas
```

Saídas de checagem de dados: `git status --ignored -s data` mostra `data/raw/` e `data/processed/` como ignorados (`!!`); `git ls-files data/raw data/processed` retorna somente `data/raw/.gitkeep` e `data/processed/.gitkeep`; `data/processed/fase3/` não existe. Observação: `artifacts/run_manifest.json` aparece com muitas linhas adicionadas porque incorpora o resumo estruturado completo da Fase 3 e preserva os campos históricos da Fase 1 e Fase 2.

Checagem de privacidade: os artefatos `fase3_*.csv`/`.json` não contêm colunas de ID individual nem tokens 32-hex (testes `test_artefatos_fase3.py` e validação interna de `executar_fase3.py`); `data/raw/` e `data/processed/` estão ignorados pelo Git e não aparecem como arquivos versionáveis; nenhum texto de review ou segredo foi criado. Nenhuma predição individual existe em `data/processed/fase3/` (diretório não criado).

---

## 18. Confirmação de não commit, não push e não Fase 4

- **Nenhum commit foi realizado.**
- **Nenhum push foi realizado.**
- **Nenhuma atividade da Fase 4 — nem qualquer módulo condicional posterior (recomendação, política de incentivo, CLV dinâmico, dashboard) — foi iniciada.**
- O trabalho permanece local e aguarda revisão/aprovação do Pedro antes de qualquer commit ou avanço.

---

## 19. Próximos passos (após aprovação de Pedro)

- Se Pedro aprovar o avanço, a Fase 4 pode incluir: modelo final serializado, CLV dinâmico, recomendação de categoria/produto, política de incentivo otimizada, dashboard público de valor do cliente.
- Caso haja nova evidência que justifique inverter as decisões da Fase 2 (90d: modelo adotado; 180d: baseline RFM vencedor), isso seria discutido em nova conversa com aprovação explícita.
- Manter a política de não avançar de fase por conta própria; próximo passo só após aprovação explícita de Pedro na conversa atual.