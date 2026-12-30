# Fase 2 — Recompra calibrada em 90 e 180 dias

**Decisão resumida (regra pré-declarada, por horizonte):**

- **90 dias — modelo adotado:** `logistica_C_0.01` com calibração Platt atendeu aos quatro critérios. No teste final, PR-AUC `0.019465` versus `0.010069` do baseline de frequência, Brier calibrado `0.005562` versus `0.005582` e razão observado/esperado `0.868`.
- **180 dias — baseline vencedor; modelo rejeitado explicitamente:** `baseline_rfm` venceu. O modelo `logistica_C_0.01` + Platt teve PR-AUC maior no teste final (`0.022376` versus `0.015416`) e IC95% de diferença de PR-AUC acima de zero, porém o Brier calibrado foi levemente pior (`0.0116768750` versus `0.0116746758`); o critério 3 falhou e a regra não foi flexibilizada.

O teste final é **um único corte mensal por horizonte** e não uma estimativa universal de desempenho futuro. Nenhum commit, push ou avanço para a Fase 3 foi realizado.

## 1. Escopo e objetivo atendido

Executar **somente a Fase 2**: avaliar, para 90 e 180 dias separadamente, se um modelo de probabilidade de recompra supera os baselines da Fase 1 de forma honesta, com calibração fora do tempo, e decidir por horizonte entre modelo e baseline.

**Executado:** validação temporal dos folds, features point-in-time pré-declaradas da Fase 1, quatro baselines obrigatórios, regressão logística regularizada e `HistGradientBoostingClassifier` (4 configurações cada, 8 candidatos por horizonte), calibração Platt ajustada apenas na calibração, métricas de ordenação/probabilidade/calibração/lift, recortes obrigatórios, bootstrap pareado por cliente e regra de adoção por horizonte.

**Não executado (fora do escopo):** CLV e valor futuro; recomendação de categoria/produto; política de incentivo; dashboard; BG/NBD, MBG/NBD, Gamma-Gamma, Cox/hazard; comunicação pública; modelo final treinado em todos os dados; modelo serializado para dashboard/produção; sensibilidade `delivered` (opcional e separada, não bloqueou o resultado principal).

## 2. Confirmação do baseline

- Repositório local: `C:\Users\!no¢\Documents\ficamais-scaffold-v0.2\ficamais`.
- Branch `main`, commit `662f6e65b7f999a713e5dbe4003b31cf5ee1b57e` (`662f6e6`), `origin/main` no mesmo commit e árvore limpa antes das alterações.
- Suíte existente: 75 testes coletados e aprovados na verificação inicial; `ruff check .` passou. Não havia divergência de branch, commit, dados, snapshots ou testes que exigisse parada.
- Dados locais ignorados presentes: 9 CSVs em `data/raw/` e 79 arquivos da Fase 1 em `data/processed/fase1/`.
- Snapshots principais usados: 19 cortes × 2 horizontes em `data/processed/fase1/principal/`. Para 90 dias há 17 cortes maduros (`2017-02-01` a `2018-06-01`); para 180 dias há 14 cortes maduros (`2017-02-01` a `2018-03-01`). Cortes imaturos não entraram em treino, calibração nem teste.
- Ambiente local: Python `3.15.3`, `numpy 2.5.5`, `pandas 3.1.2`, `scipy 1.18.1`, `scikit-learn 1.9.1`, `ficamais 0.2.0`. O CI usa Python `3.11` e `3.13` com `pip install -e ".[dev]"`; foi adicionada apenas a dependência direta `scikit-learn>=1.9,<1.10` em `pyproject.toml` (e sincronizada em `requirements.txt`, que não é usado pelo CI). A faixa `<1.10` evita a 1.10.0, que declara `Requires-Python >=3.12`; a versão 1.9.1 declara `Requires-Python >=3.11` e possui wheels `cp311`/`cp313`. O CI não foi executado localmente.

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
| `primeira_compra` | data bruta; informação temporal representada por `tenure_dias` e `grupo_cliente` |
| `ultima_compra` | data bruta; informação temporal representada por `recencia_dias` |
| `data_corte` | data bruta que define o fold; não é feature |
| `janela_completa` | metadado de maturidade/censura dependente do futuro |
| `tem_historico_antes_2017` | redundante com `grupo_cliente`/origem histórica; evitou duplicidade |
| `ja_recorrente_ate_corte` | complemento exato de `compra_unica_ate_corte`/pedidos |
| `compras_futuras` | desfecho futuro |
| `primeira_recompra` | data futura da recompra |
| `recomprou` | desfecho futuro |
| `censurado` | metadado de maturidade/censura |
| `rotulo_recompra` | alvo binário |
| `tempo_ate_recompra_dias` | tempo até o evento futuro; proibido |

Notas de pré-processamento: `log1p` foi usado apenas nas 10 colunas numéricas não negativas e assimétricas listadas; `atraso_medio_dias` ficou sem `log1p` por poder ser negativo; imputação mediana, indicadores de ausência, escala e agrupamento de categorias são ajustados apenas no treino de cada fold. `grupo_cliente` tem apenas duas categorias observadas nos dados principais; o agrupamento usa `min_frequencia=30` e sempre cria colunas explícitas `__rara__`, `__desconhecida__` e `__ausente__` (testado com categoria nova no teste). Não foi feito target encoding, feature selection, SMOTE, undersampling ou oversampling; não foi usado `class_weight`. Todas as 15 features pré-declaradas foram mantidas.

## 4. Folds, contagens, datas máximas de desfecho e purga

Os folds são exatamente os pré-declarados na especificação da fase:

- **180 dias:** Fold A treino `2017-02..2017-04`, calibração `2017-05..2017-06`, teste `2017-12`; Fold B treino `2017-02..2017-05`, calibração `2017-06..2017-07`, teste `2018-02`; final treino `2017-02..2017-06`, calibração `2017-07..2017-08`, teste `2018-03`.
- **90 dias:** Fold A treino `2017-02..2017-07`, calibração `2017-08..2017-09`, teste `2017-12`; Fold B treino `2017-02..2017-09`, calibração `2017-10..2017-11`, teste `2018-02`; Fold C treino `2017-02..2017-11`, calibração `2017-12..2018-01`, teste `2018-04`; final treino `2017-02..2018-01`, calibração `2018-02..2018-03`, teste `2018-06`.

| H | Fold | Tipo | Treino (cortes) | Calibração (cortes) | Corte teste | Fim máx. desfecho treino | Fim máx. desfecho calib. | Treino n / clientes / positivos | Calibração n / clientes / positivos | Teste n / clientes / positivos |
|---|---|---|---|---|---|---|---|---|---|---|
| 90 | A | selecao | 2017-02-01 a 2017-07-01 | 2017-08-01 a 2017-09-01 | 2017-12-01 | 2017-09-29 | 2017-11-30 | 42163 / 14274 / 359 | 40322 / 22226 / 344 | 37883 / 37883 / 303 |
| 90 | B | selecao | 2017-02-01 a 2017-09-01 | 2017-10-01 a 2017-11-01 | 2018-02-01 | 2017-11-30 | 2018-01-30 | 82485 / 22226 / 703 | 56994 / 30693 / 523 | 50273 / 50273 / 343 |
| 90 | C | selecao | 2017-02-01 a 2017-11-01 | 2017-12-01 a 2018-01-01 | 2018-04-01 | 2018-01-30 | 2018-04-01 | 139479 / 30693 / 1226 | 81205 / 43322 / 620 | 63561 / 63561 / 428 |
| 90 | final | final | 2017-02-01 a 2018-01-01 | 2018-02-01 a 2018-03-01 | 2018-06-01 | 2018-04-01 | 2018-05-30 | 220684 / 43322 / 1846 | 106903 / 56630 / 738 | 76845 / 76845 / 432 |
| 180 | A | selecao | 2017-02-01 a 2017-04-01 | 2017-05-01 a 2017-06-01 | 2017-12-01 | 2017-09-28 | 2017-11-28 | 9086 / 5306 / 131 | 18803 / 11172 / 287 | 37883 / 37883 / 515 |
| 180 | B | selecao | 2017-02-01 a 2017-05-01 | 2017-06-01 a 2017-07-01 | 2018-02-01 | 2017-10-28 | 2017-12-28 | 16717 / 7631 / 242 | 25446 / 14274 / 403 | 50273 / 50273 / 591 |
| 180 | final | final | 2017-02-01 a 2017-06-01 | 2017-07-01 a 2017-08-01 | 2018-03-01 | 2017-11-28 | 2018-01-28 | 27889 / 11172 / 418 | 32370 / 18096 / 514 | 56630 / 56630 / 670 |

Validação programática em `validar_folds` e `montar_particao`: todos os cortes usados têm `corte + horizonte <= 2018-09-01`; a calibração é estritamente posterior ao treino e anterior ao teste; o fim máximo da janela de desfecho de treino e de calibração é `<=` ao corte de teste em todos os folds (`purga_treino_ok` e `purga_calibracao_ok` verdadeiros); e cada partição exige `janela_completa=True` e rótulo não nulo. As datas máximas de fim de desfecho (fim semiaberto da janela) aparecem na tabela acima; por exemplo, no fold final de 90 dias o treino termina em `2018-04-01` e a calibração em `2018-05-30`, ambos antes do teste `2018-06-01`; no fold final de 180 dias, treino `2017-11-28` e calibração `2018-01-28`, antes de `2018-03-01`.

Não houve shuffle, amostragem aleatória nem descarte de linhas dentro dos snapshots selecionados. A única seleção é a matriz temporal pré-declarada; clientes podem se repetir entre cortes (por isso treino e calibração mostram mais linhas que clientes únicos). Os snapshots imaturos disponíveis além dos cortes maduros não foram usados (`2018-07`/`2018-08` para 90 dias; `2018-04` a `2018-08` para 180 dias).

## 5. Baselines e suavização

Todos os quatro baselines foram ajustados **somente no treino de cada fold** e avaliados no mesmo teste dos modelos:

1. `baseline_constante`: prevalência de positivos do treino.
2. `baseline_recencia`: faixas da Fase 1 `0-30`, `31-90`, `91-180`, `181-365`, `>365` dias de recência.
3. `baseline_frequencia`: frequência histórica `1`, `2`, `3+`.
4. `baseline_rfm`: segmentos RFM pré-declarados da Fase 1 (`alto_valor`, `frio`, `medio`, `baixo`) pela função `classificar_segmento_rfm`.

Para os baselines de grupo foi usada suavização igual para todos, com `alpha = 50` fixado antes da avaliação e sem ajuste no teste:

`p(grupo) = (positivos_g + alpha * p_global_treino) / (n_g + alpha)`

Grupo sem observação no treino recebe `p_global_treino`. O baseline constante não é suavizado. As regras de recência, frequência e RFM são as mesmas da Fase 1; não houve redefinição nem escolha de `alpha` olhando o teste final.

## 6. Modelos, grades, calibração e seleção sem teste final

**Pré-processamento compartilhado:** `log1p` nas 10 numéricas não negativas; imputação mediana com indicador nas colunas de ausência; imputação + escala padrão no treino; agrupamento de `grupo_cliente` com `min_frequencia=30` e one-hot com as três sentinelas explícitas; tudo dentro de um `Pipeline` ajustado novamente em cada fold de treino.

**Regressão logística regularizada (L2):** `C` em `{0.01, 0.1, 1.0, 10.0}` (4 configurações), `solver=lbfgs`, `l1_ratio=0.0`, `max_iter=2000`, seed `42`. Sem `class_weight`.

**HistGradientBoostingClassifier:** 4 configurações pré-declaradas, todas com `early_stopping=False`, `class_weight=None` e `random_state=42`:

| Candidato | `max_iter` | `learning_rate` | `max_leaf_nodes` | `min_samples_leaf` | `l2_regularization` |
|---|---|---|---|---|---|
| `hist_gb_1` | 100 | 0.05 | 15 | 40 | 0.0 |
| `hist_gb_2` | 200 | 0.05 | 15 | 40 | 0.0 |
| `hist_gb_3` | 100 | 0.10 | 31 | 60 | 1.0 |
| `hist_gb_4` | 200 | 0.05 | 31 | 60 | 1.0 |

Assim, há no máximo 4 configurações por família por horizonte (limite de 6), 8 candidatos por horizonte, sem busca aleatória, sem `class_weight` e sem reamostragem. A semente global é `42`.

**Calibração:** Platt/logística sobre o logito da probabilidade bruta, ajustada **exclusivamente no conjunto de calibração de cada fold**, com `C=1e6`; sem isotonic. Para proteção apenas numérica do logito, o score é limitado a `[1e-15, 1-1e-15]`; as probabilidades finais são validadas em `[0, 1]`. O log loss usa o mesmo `epsilon=1e-15` documentado, somente no cálculo da métrica. As versões **não calibrada** e **Platt** são reportadas tanto na seleção quanto no teste final; a decisão de adoção usa sempre a versão calibrada pré-declarada.

**Seleção sem o teste final:** o baseline vencedor é o de maior PR-AUC média nos folds de seleção; o modelo escolhido é o de maior PR-AUC média (versão Platt) entre os 8 candidatos, com desempate por menor Brier médio e depois pela ordem pré-declarada. O script só ajusta o teste final depois de calcular essas médias e escolher os vencedores; o corte de teste final nunca entra em nenhuma escolha. A título de transparência, o teste final também avalia o vencedor da família HGB e todos os baselines, mas a decisão usa apenas o modelo escolhido contra o melhor baseline.

Resultado da seleção (sem usar teste final):

- **90 dias:** baseline `baseline_frequencia` (PR-AUC média `0.010805`); modelo `logistica_C_0.01` (PR-AUC média `0.021585`); vencedor HGB `hist_gb_1` (`0.011238`). Modelo escolhido: `logistica_C_0.01`.
- **180 dias:** baseline `baseline_rfm` (PR-AUC média `0.016155`); modelo `logistica_C_0.01` (`0.016595`); vencedor HGB `hist_gb_3` (`0.012762`). Modelo escolhido: `logistica_C_0.01`. A margem sobre o RFM foi pequena (`+0.000439`), com o modelo perdendo no Fold A (`0.017150` versus `0.017906`) e vencendo no Fold B (`0.016040` versus `0.014404`).

## 7. Métricas dos folds de seleção

Médias das métricas por fold de seleção (3 folds em 90 dias; 2 folds em 180 dias). `PR-AUC A/B/C` são os valores por fold; `Calibração=nenhuma` é a probabilidade bruta e `platt` é a versão calibrada. Em 180 dias não existe Fold C (`n/d`). As contagens de cada partição (linhas, clientes únicos, positivos e prevalência) estão na tabela da seção 4 e repetidas por linha em `artifacts/fase2_metricas.csv`.

### 7.1 Horizonte 90 dias

| Candidato | Calibração | PR-AUC A | PR-AUC B | PR-AUC C | PR-AUC média | PR-AUC/Prev média | ROC-AUC média | Brier média | Brier skill média | Log loss média |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline_constante | nenhuma | 0.007998 | 0.006823 | 0.006734 | 0.007185 | 1.000000 | 0.500000 | 0.007135 | 0.000000 | 0.042754 |
| baseline_recencia | nenhuma | 0.009403 | 0.008417 | 0.008410 | 0.008743 | 1.219393 | 0.562917 | 0.007131 | 0.000617 | 0.042503 |
| baseline_frequencia | nenhuma | 0.009136 | 0.011252 | 0.012026 | 0.010805 | 1.525811 | 0.539851 | 0.007123 | 0.001867 | 0.042305 |
| baseline_rfm | nenhuma | 0.010410 | 0.009639 | 0.009398 | 0.009816 | 1.369993 | 0.564690 | 0.007123 | 0.001748 | 0.042265 |
| logistica_C_0.01 | nenhuma | 0.018521 | 0.022944 | 0.023289 | 0.021585 | 3.045696 | 0.593002 | 0.007106 | 0.004199 | 0.041838 |
| logistica_C_0.01 | platt | 0.018521 | 0.022944 | 0.023289 | 0.021585 | 3.045696 | 0.593002 | 0.007108 | 0.003928 | 0.041890 |
| logistica_C_0.1 | nenhuma | 0.017221 | 0.021722 | 0.021202 | 0.020048 | 2.828515 | 0.592991 | 0.007106 | 0.004313 | 0.041846 |
| logistica_C_0.1 | platt | 0.017221 | 0.021722 | 0.021202 | 0.020048 | 2.828515 | 0.592991 | 0.007107 | 0.004140 | 0.041885 |
| logistica_C_1.0 | nenhuma | 0.013418 | 0.022792 | 0.020773 | 0.018995 | 2.701094 | 0.593089 | 0.007109 | 0.003923 | 0.041889 |
| logistica_C_1.0 | platt | 0.013418 | 0.022792 | 0.020773 | 0.018995 | 2.701094 | 0.593089 | 0.007109 | 0.003814 | 0.041926 |
| logistica_C_10.0 | nenhuma | 0.015799 | 0.022727 | 0.020868 | 0.019798 | 2.801777 | 0.592943 | 0.007109 | 0.003882 | 0.041891 |
| logistica_C_10.0 | platt | 0.015799 | 0.022727 | 0.020868 | 0.019798 | 2.801777 | 0.592943 | 0.007109 | 0.003784 | 0.041929 |
| hist_gb_1 | nenhuma | 0.010156 | 0.009975 | 0.013583 | 0.011238 | 1.582970 | 0.561588 | 0.007188 | -0.007182 | 0.043311 |
| hist_gb_1 | platt | 0.010156 | 0.009975 | 0.013583 | 0.011238 | 1.582970 | 0.561588 | 0.007166 | -0.003933 | 0.043090 |
| hist_gb_2 | nenhuma | 0.009798 | 0.009022 | 0.012000 | 0.010273 | 1.443107 | 0.557974 | 0.007265 | -0.017833 | 0.044225 |
| hist_gb_2 | platt | 0.009798 | 0.009022 | 0.012000 | 0.010273 | 1.443107 | 0.557974 | 0.007196 | -0.008115 | 0.043560 |
| hist_gb_3 | nenhuma | 0.010023 | 0.009860 | 0.010858 | 0.010247 | 1.436904 | 0.554050 | 0.007210 | -0.010222 | 0.044439 |
| hist_gb_3 | platt | 0.010023 | 0.009860 | 0.010858 | 0.010247 | 1.436904 | 0.554050 | 0.007172 | -0.004980 | 0.043459 |
| hist_gb_4 | nenhuma | 0.010041 | 0.010199 | 0.011086 | 0.010442 | 1.465528 | 0.552807 | 0.007208 | -0.009838 | 0.044431 |
| hist_gb_4 | platt | 0.010041 | 0.010199 | 0.011086 | 0.010442 | 1.465528 | 0.552807 | 0.007174 | -0.005278 | 0.043536 |

### 7.2 Horizonte 180 dias

| Candidato | Calibração | PR-AUC A | PR-AUC B | PR-AUC C | PR-AUC média | PR-AUC/Prev média | ROC-AUC média | Brier média | Brier skill média | Log loss média |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline_constante | nenhuma | 0.013594 | 0.011756 | n/d | 0.012675 | 1.000000 | 0.500000 | 0.012518 | 0.000000 | 0.068078 |
| baseline_recencia | nenhuma | 0.014319 | 0.013526 | n/d | 0.013923 | 1.101954 | 0.525391 | 0.012516 | 0.000156 | 0.068098 |
| baseline_frequencia | nenhuma | 0.015082 | 0.012809 | n/d | 0.013946 | 1.099506 | 0.511145 | 0.012517 | 0.000093 | 0.068078 |
| baseline_rfm | nenhuma | 0.017906 | 0.014404 | n/d | 0.016155 | 1.271217 | 0.545744 | 0.012507 | 0.000880 | 0.067787 |
| logistica_C_0.01 | nenhuma | 0.017150 | 0.016040 | n/d | 0.016595 | 1.312954 | 0.563825 | 0.012506 | 0.000992 | 0.067624 |
| logistica_C_0.01 | platt | 0.017150 | 0.016040 | n/d | 0.016595 | 1.312954 | 0.563825 | 0.012509 | 0.000663 | 0.067771 |
| logistica_C_0.1 | nenhuma | 0.016725 | 0.014305 | n/d | 0.015515 | 1.223535 | 0.545859 | 0.012512 | 0.000449 | 0.067925 |
| logistica_C_0.1 | platt | 0.016725 | 0.014305 | n/d | 0.015515 | 1.223535 | 0.545859 | 0.012516 | 0.000154 | 0.067990 |
| logistica_C_1.0 | nenhuma | 0.015735 | 0.014369 | n/d | 0.015052 | 1.189867 | 0.531100 | 0.012520 | -0.000119 | 0.068745 |
| logistica_C_1.0 | platt | 0.015735 | 0.014369 | n/d | 0.015052 | 1.189867 | 0.531100 | 0.012521 | -0.000219 | 0.068338 |
| logistica_C_10.0 | nenhuma | 0.015540 | 0.014342 | n/d | 0.014941 | 1.181566 | 0.525565 | 0.012526 | -0.000566 | 0.070126 |
| logistica_C_10.0 | platt | 0.015540 | 0.014342 | n/d | 0.014941 | 1.181566 | 0.525565 | 0.012523 | -0.000408 | 0.068380 |
| hist_gb_1 | nenhuma | 0.012877 | 0.012419 | n/d | 0.012648 | 1.001832 | 0.502023 | 0.012786 | -0.021126 | 0.073156 |
| hist_gb_1 | platt | 0.012877 | 0.012419 | n/d | 0.012648 | 1.001832 | 0.502023 | 0.012797 | -0.022171 | 0.072261 |
| hist_gb_2 | nenhuma | 0.012786 | 0.011921 | n/d | 0.012354 | 0.977297 | 0.492307 | 0.012944 | -0.033681 | 0.078749 |
| hist_gb_2 | platt | 0.012786 | 0.011921 | n/d | 0.012354 | 0.977297 | 0.492307 | 0.012835 | -0.025351 | 0.073599 |
| hist_gb_3 | nenhuma | 0.013372 | 0.012152 | n/d | 0.012762 | 1.008670 | 0.501909 | 0.012920 | -0.031474 | 0.080696 |
| hist_gb_3 | platt | 0.013372 | 0.012152 | n/d | 0.012762 | 1.008670 | 0.501909 | 0.012734 | -0.017217 | 0.071956 |
| hist_gb_4 | nenhuma | 0.012943 | 0.011737 | n/d | 0.012340 | 0.975240 | 0.490619 | 0.012918 | -0.031497 | 0.080138 |
| hist_gb_4 | platt | 0.012943 | 0.011737 | n/d | 0.012340 | 0.975240 | 0.490619 | 0.012770 | -0.020254 | 0.072542 |

Leitura: a logística com `C=0.01` foi a melhor em PR-AUC média em ambos os horizontes e venceu o baseline em todos os folds de 90 dias; em 180 dias a vantagem média sobre o RFM foi pequena. O HGB ficou abaixo dos baselines em Brier (skill negativo em todas as configurações testadas) e não foi escolhido. A calibração Platt não altera PR-AUC/ROC-AUC (transformação monotônica); nos folds de seleção de 90 dias ela melhora Brier/log loss do HGB, mas tem efeito pequeno e até levemente negativo em algumas configurações logísticas (por exemplo, Brier médio `0.007108` versus `0.007106` em `C=0.01`). Em 180 dias o Platt piorou levemente o Brier médio da logística (`0.012509` versus `0.012506`). No teste final de 90 dias, o Platt melhorou o Brier da logística escolhida (`0.005562` versus `0.005564`) e o log loss (`0.034136` versus `0.034325`); no teste final de 180 dias, piorou o Brier (`0.011677` versus `0.011670`).

## 8. Métricas do teste final

Cada horizonte tem um único corte de teste final; no teste final cada cliente aparece uma vez, então `n linhas = clientes únicos`. A tabela traz as versões não calibrada e Platt e todos os baselines; a decisão usa o modelo escolhido (Platt) contra o melhor baseline.

| H | Candidato | Calibração | n linhas | Positivos | Prevalência | PR-AUC | PR-AUC/Prev | ROC-AUC | Brier | Brier skill | Log loss | Média prevista | O/E |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 90 | baseline_constante | nenhuma | 76845 | 432 | 0.005622 | 0.005622 | 1.000000 | 0.500000 | 0.005598 | 0.000000 | 0.035245 | 0.008365 | 0.672059 |
| 90 | baseline_recencia | nenhuma | 76845 | 432 | 0.005622 | 0.007190 | 1.279022 | 0.568473 | 0.005590 | 0.001341 | 0.034728 | 0.007307 | 0.769352 |
| 90 | baseline_frequencia | nenhuma | 76845 | 432 | 0.005622 | 0.010069 | 1.791073 | 0.535478 | 0.005582 | 0.002876 | 0.034795 | 0.008428 | 0.667064 |
| 90 | baseline_rfm | nenhuma | 76845 | 432 | 0.005622 | 0.007314 | 1.301045 | 0.581908 | 0.005591 | 0.001233 | 0.034736 | 0.007553 | 0.744264 |
| 90 | logistica_C_0.01 | nenhuma | 76845 | 432 | 0.005622 | 0.019465 | 3.462468 | 0.593540 | 0.005564 | 0.005953 | 0.034325 | 0.007453 | 0.754304 |
| 90 | logistica_C_0.01 | platt | 76845 | 432 | 0.005622 | 0.019465 | 3.462468 | 0.593540 | 0.005562 | 0.006393 | 0.034136 | 0.006474 | 0.868408 |
| 90 | hist_gb_1 | nenhuma | 76845 | 432 | 0.005622 | 0.013867 | 2.466725 | 0.598904 | 0.005595 | 0.000512 | 0.034605 | 0.007735 | 0.726804 |
| 90 | hist_gb_1 | platt | 76845 | 432 | 0.005622 | 0.013867 | 2.466725 | 0.598904 | 0.005583 | 0.002534 | 0.034358 | 0.006632 | 0.847702 |
| 180 | baseline_constante | nenhuma | 56630 | 670 | 0.011831 | 0.011831 | 1.000000 | 0.500000 | 0.011701 | 0.000000 | 0.064620 | 0.014988 | 0.789378 |
| 180 | baseline_recencia | nenhuma | 56630 | 670 | 0.011831 | 0.013961 | 1.180047 | 0.550503 | 0.011686 | 0.001274 | 0.064061 | 0.011912 | 0.993230 |
| 180 | baseline_frequencia | nenhuma | 56630 | 670 | 0.011831 | 0.012870 | 1.087817 | 0.507251 | 0.011698 | 0.000257 | 0.064641 | 0.015094 | 0.783840 |
| 180 | baseline_rfm | nenhuma | 56630 | 670 | 0.011831 | 0.015416 | 1.303039 | 0.565056 | 0.011675 | 0.002265 | 0.063773 | 0.012608 | 0.938392 |
| 180 | logistica_C_0.01 | nenhuma | 56630 | 670 | 0.011831 | 0.022376 | 1.891297 | 0.585128 | 0.011670 | 0.002647 | 0.063639 | 0.013170 | 0.898364 |
| 180 | logistica_C_0.01 | platt | 56630 | 670 | 0.011831 | 0.022376 | 1.891297 | 0.585128 | 0.011677 | 0.002077 | 0.063903 | 0.014716 | 0.803992 |
| 180 | hist_gb_3 | nenhuma | 56630 | 670 | 0.011831 | 0.013459 | 1.137547 | 0.532772 | 0.011974 | -0.023327 | 0.069654 | 0.012043 | 0.982394 |
| 180 | hist_gb_3 | platt | 56630 | 670 | 0.011831 | 0.013459 | 1.137547 | 0.532772 | 0.011989 | -0.024585 | 0.068369 | 0.016284 | 0.726531 |

**90 dias:** `logistica_C_0.01` + Platt teve PR-AUC `0.019465` (`3.462x` a prevalência) contra `0.010069` do `baseline_frequencia`; Brier `0.005562` contra `0.005582`; Brier skill `0.006393` contra `0.002876`; log loss `0.034136` contra `0.034795`; O/E `0.868` contra `0.667`. A calibração Platt melhorou Brier, log loss e calibração global em relação à versão bruta, sem mudar a ordenação.

**180 dias:** `logistica_C_0.01` + Platt teve PR-AUC `0.022376` contra `0.015416` do `baseline_rfm` e O/E `0.804` dentro de `[0,80, 1,25]`, mas o Brier calibrado foi `0.0116768750` contra `0.0116746758` do baseline. A versão não calibrada tinha Brier `0.011670` (melhor que o baseline e que o Platt), porém a regra pré-declarada usa a versão calibrada: **critério 3 falhou e o modelo foi rejeitado**. O HGB finalista (`hist_gb_3`) teve PR-AUC `0.013459` e Brier Platt `0.011989`, sem disputar a adoção.

## 9. Lift, precisão e recall no orçamento

Orçamentos pré-declarados de 1%, 5% e 10% dos clientes ordenados pela probabilidade prevista; `k = ceil(fracao * n)`, com desempate estável pela ordem de entrada. Lift = precisão no topo / prevalência do teste.

| H | Candidato | Calibração | Orçamento | n contatados | Positivos no topo | Precisão | Recall | Lift | Limiar |
|---|---|---|---|---|---|---|---|---|---|
| 90 | baseline_frequencia | nenhuma | 0.010000 | 769 | 23 | 0.029909 | 0.053241 | 5.320266 | 0.024286 |
| 90 | baseline_frequencia | nenhuma | 0.050000 | 3843 | 48 | 0.012490 | 0.111111 | 2.221789 | 0.007818 |
| 90 | baseline_frequencia | nenhuma | 0.100000 | 7685 | 69 | 0.008979 | 0.159722 | 1.597118 | 0.007818 |
| 90 | logistica_C_0.01 | platt | 0.010000 | 769 | 32 | 0.041612 | 0.074074 | 7.402110 | 0.020556 |
| 90 | logistica_C_0.01 | platt | 0.050000 | 3843 | 58 | 0.015092 | 0.134259 | 2.684661 | 0.009223 |
| 90 | logistica_C_0.01 | platt | 0.100000 | 7685 | 97 | 0.012622 | 0.224537 | 2.245224 | 0.008145 |
| 180 | baseline_rfm | nenhuma | 0.010000 | 567 | 20 | 0.035273 | 0.029851 | 2.981389 | 0.015568 |
| 180 | baseline_rfm | nenhuma | 0.050000 | 2832 | 56 | 0.019774 | 0.083582 | 1.671347 | 0.015568 |
| 180 | baseline_rfm | nenhuma | 0.100000 | 5663 | 94 | 0.016599 | 0.140299 | 1.402985 | 0.015568 |
| 180 | logistica_C_0.01 | platt | 0.010000 | 567 | 36 | 0.063492 | 0.053731 | 5.366501 | 0.025981 |
| 180 | logistica_C_0.01 | platt | 0.050000 | 2832 | 86 | 0.030367 | 0.128358 | 2.566711 | 0.020813 |
| 180 | logistica_C_0.01 | platt | 0.100000 | 5663 | 137 | 0.024192 | 0.204478 | 2.044776 | 0.018645 |

O modelo melhora o ranking no topo em ambos os horizontes, inclusive em 180 dias, onde foi rejeitado pela regra de Brier: no topo de 1%, lift `7.40` (90d) e `5.37` (180d) contra `5.32` e `2.98` dos respectivos baselines. Isso mede utilidade de **ordenação**, não ganho causal, lucro ou retorno de campanha; não há custo de incentivo, margem ou desenho aleatório nesta fase.

## 10. Faixas de calibração

Faixas por decis de probabilidade prevista da versão Platt do modelo escolhido no teste final; `Diferença = média prevista - prevalência observada` (positiva = superprevisão) e `O/E = observado / previsto`.

| H | Faixa | n | Positivos | Prev. observada | Média prevista | Diferença | O/E | Prob. mín. | Prob. máx. |
|---|---|---|---|---|---|---|---|---|---|
| 90 | 1 | 7685 | 34 | 0.004424 | 0.003598 | -0.000826 | 1.229458 | 0.001116 | 0.004373 |
| 90 | 2 | 7684 | 32 | 0.004164 | 0.004762 | 0.000597 | 0.874574 | 0.004373 | 0.005049 |
| 90 | 3 | 7685 | 24 | 0.003123 | 0.005229 | 0.002106 | 0.597275 | 0.005049 | 0.005381 |
| 90 | 4 | 7684 | 38 | 0.004945 | 0.005513 | 0.000567 | 0.897078 | 0.005381 | 0.005638 |
| 90 | 5 | 7685 | 37 | 0.004815 | 0.005763 | 0.000949 | 0.835398 | 0.005638 | 0.005893 |
| 90 | 6 | 7684 | 39 | 0.005075 | 0.006032 | 0.000956 | 0.841460 | 0.005893 | 0.006179 |
| 90 | 7 | 7684 | 33 | 0.004295 | 0.006351 | 0.002056 | 0.676241 | 0.006179 | 0.006544 |
| 90 | 8 | 7685 | 43 | 0.005595 | 0.006809 | 0.001214 | 0.821753 | 0.006545 | 0.007121 |
| 90 | 9 | 7684 | 55 | 0.007158 | 0.007578 | 0.000420 | 0.944514 | 0.007122 | 0.008145 |
| 90 | 10 | 7685 | 97 | 0.012622 | 0.013101 | 0.000479 | 0.963443 | 0.008145 | 0.583071 |
| 180 | 1 | 5663 | 50 | 0.008829 | 0.009792 | 0.000962 | 0.901708 | 0.004428 | 0.011214 |
| 180 | 2 | 5663 | 39 | 0.006887 | 0.011844 | 0.004957 | 0.581467 | 0.011214 | 0.012353 |
| 180 | 3 | 5663 | 53 | 0.009359 | 0.012715 | 0.003356 | 0.736039 | 0.012353 | 0.013053 |
| 180 | 4 | 5663 | 64 | 0.011301 | 0.013353 | 0.002052 | 0.846338 | 0.013053 | 0.013649 |
| 180 | 5 | 5663 | 54 | 0.009536 | 0.013945 | 0.004409 | 0.683820 | 0.013649 | 0.014247 |
| 180 | 6 | 5663 | 72 | 0.012714 | 0.014572 | 0.001858 | 0.872499 | 0.014247 | 0.014906 |
| 180 | 7 | 5663 | 64 | 0.011301 | 0.015282 | 0.003981 | 0.739508 | 0.014906 | 0.015702 |
| 180 | 8 | 5663 | 60 | 0.010595 | 0.016201 | 0.005606 | 0.653974 | 0.015702 | 0.016760 |
| 180 | 9 | 5663 | 77 | 0.013597 | 0.017578 | 0.003981 | 0.773527 | 0.016760 | 0.018644 |
| 180 | 10 | 5663 | 137 | 0.024192 | 0.021873 | -0.002319 | 1.106017 | 0.018645 | 0.045593 |

Em 90 dias o modelo superpreve ligeiramente na média (previsto `0.006474`, observado `0.005622`, O/E `0.868`), com subprevisão na faixa 1, superprevisão nas faixas intermediárias e melhor aderência nas faixas 9 e 10. Em 180 dias a superprevisão média é maior (previsto `0.014716`, observado `0.011804`, O/E `0.804`), com O/E abaixo de 1 nas faixas 1 a 9 e subprevisão na faixa superior; a calibração não é uniforme e o O/E global está próximo do limite inferior da regra. Isso reforça a leitura cautelosa das probabilidades, especialmente em 180 dias.

## 11. Recortes obrigatórios do teste final

Cada recorte compara o modelo escolhido (Platt) e o melhor baseline do horizonte no mesmo teste final.

| H | Recorte | Grupo | Candidato | Calibração | n | Positivos | Prevalência | PR-AUC | Brier | Média prevista | Prev. observada | Diferença | O/E |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 90 | Compra única vs recorrente | Compra única | logistica_C_0.01 | platt | 74541 | 389 | 0.005219 | 0.007399 | 0.005190 | 0.005978 | 0.005219 | 0.000759 | 0.873025 |
| 90 | Compra única vs recorrente | Compra única | baseline_frequencia | nenhuma | 74541 | 389 | 0.005219 | 0.005219 | 0.005198 | 0.007818 | 0.005219 | 0.002599 | 0.667539 |
| 90 | Compra única vs recorrente | Já recorrente | logistica_C_0.01 | platt | 2304 | 43 | 0.018663 | 0.118501 | 0.017586 | 0.022519 | 0.018663 | 0.003856 | 0.828758 |
| 90 | Compra única vs recorrente | Já recorrente | baseline_frequencia | nenhuma | 2304 | 43 | 0.018663 | 0.050300 | 0.017986 | 0.028158 | 0.018663 | 0.009495 | 0.662798 |
| 90 | Incidente vs prevalente | Incidente observado | logistica_C_0.01 | platt | 76552 | 430 | 0.005617 | 0.019445 | 0.005557 | 0.006482 | 0.005617 | 0.000865 | 0.866584 |
| 90 | Incidente vs prevalente | Incidente observado | baseline_frequencia | nenhuma | 76552 | 430 | 0.005617 | 0.010036 | 0.005577 | 0.008427 | 0.005617 | 0.002810 | 0.666536 |
| 90 | Incidente vs prevalente | Prevalente | logistica_C_0.01 | platt | 293 | 2 | 0.006826 | 0.101852 | 0.006715 | 0.004303 | 0.006826 | -0.002523 | 1.586300 |
| 90 | Incidente vs prevalente | Prevalente | baseline_frequencia | nenhuma | 293 | 2 | 0.006826 | 0.045080 | 0.006690 | 0.008492 | 0.006826 | 0.001666 | 0.803792 |
| 180 | Compra única vs recorrente | Compra única | logistica_C_0.01 | platt | 54948 | 600 | 0.010919 | 0.013536 | 0.010809 | 0.014429 | 0.010919 | 0.003510 | 0.756764 |
| 180 | Compra única vs recorrente | Compra única | baseline_rfm | nenhuma | 54948 | 600 | 0.010919 | 0.012129 | 0.010800 | 0.012395 | 0.010919 | 0.001476 | 0.880944 |
| 180 | Compra única vs recorrente | Já recorrente | logistica_C_0.01 | platt | 1682 | 70 | 0.041617 | 0.076581 | 0.040023 | 0.024073 | 0.041617 | -0.017544 | 1.728754 |
| 180 | Compra única vs recorrente | Já recorrente | baseline_rfm | nenhuma | 1682 | 70 | 0.041617 | 0.049839 | 0.040237 | 0.019560 | 0.041617 | -0.022057 | 2.127655 |
| 180 | Incidente vs prevalente | Incidente observado | logistica_C_0.01 | platt | 56337 | 665 | 0.011804 | 0.022372 | 0.011651 | 0.014742 | 0.011804 | 0.002938 | 0.800697 |
| 180 | Incidente vs prevalente | Incidente observado | baseline_rfm | nenhuma | 56337 | 665 | 0.011804 | 0.015383 | 0.011648 | 0.012596 | 0.011804 | 0.000792 | 0.937157 |
| 180 | Incidente vs prevalente | Prevalente | logistica_C_0.01 | platt | 293 | 5 | 0.017065 | 0.092407 | 0.016748 | 0.009608 | 0.017065 | -0.007457 | 1.776197 |
| 180 | Incidente vs prevalente | Prevalente | baseline_rfm | nenhuma | 293 | 5 | 0.017065 | 0.053652 | 0.016774 | 0.014998 | 0.017065 | -0.002067 | 1.137816 |

Os recortes de **compra única** concentram a maior parte dos clientes; **já recorrente** tem `n=2.304` (43 positivos) em 90 dias e `n=1.682` (70 positivos) em 180 dias. **Prevalente** é muito pequeno (`n=293`, 2 positivos em 90 dias; 5 positivos em 180 dias): as métricas de ranking e calibração desses grupos são instáveis e não sustentam conclusões fortes. Em 90 dias o modelo tem PR-AUC maior em todos os recortes, mas Brier levemente pior no recorte prevalente (2 positivos). Em 180 dias o modelo tem PR-AUC maior em todos os recortes, porém Brier praticamente empatado ou pior em compra única/incidente e O/E distante de 1 no recorte já recorrente (`1.729` modelo, `2.128` baseline). Não se deve superinterpretar essas fatias pequenas.

## 12. Bootstrap pareado por cliente e regra de adoção

Bootstrap com **1.000 reamostragens** (acima do mínimo de 500), semente `42`, unidade de reamostragem `customer_unique_id` (todas as linhas do mesmo cliente entram juntas; o teste sintético cobre cliente repetido, e no teste final há uma linha por cliente). Intervalos percentuais de 95% (2,5% e 97,5%). `ΔBrier = Brier_modelo - Brier_baseline` (negativo favorece o modelo). Critérios: (1) modelo supera baseline em PR-AUC média na seleção; (2) ΔPR-AUC final > 0 e limite inferior IC95 > 0; (3) Brier calibrado final <= baseline; (4) O/E final em `[0.80, 1.25]`.

| Horizonte | Modelo (Platt) | Melhor baseline | ΔPR-AUC observado | IC95 ΔPR-AUC | ΔBrier observado | IC95 ΔBrier | Critério 1 | Critério 2 | Critério 3 | Critério 4 | Decisão |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 90 | `logistica_C_0.01` | `baseline_frequencia` | `+0.009396` | `[+0.003729, +0.019407]` | `-0.0000197` | `[-0.0000440, -0.0000029]` | sim | sim | sim | sim | **modelo adotado** |
| 180 | `logistica_C_0.01` | `baseline_rfm` | `+0.006960` | `[+0.004314, +0.012871]` | `+0.0000022` | `[-0.0000055, +0.0000099]` | sim | sim | **não** | sim | **baseline vencedor; modelo rejeitado** |

Detalhes dos valores da regra:

- **90 dias:** PR-AUC seleção `0.0215847` (modelo) > `0.0108048` (baseline); ΔPR-AUC final `+0.00939609`, IC95 inferior `+0.00372897 > 0`; Brier final `0.00556184 <= 0.00558153`; O/E `0.868408` em `[0.80, 1.25]`. Todos os critérios atendidos. Validações do bootstrap: 1.000/1.000 reamostragens válidas para PR-AUC e Brier, 76.845 clientes.
- **180 dias:** PR-AUC seleção `0.0165946` > `0.0161551`; ΔPR-AUC final `+0.00695979`, IC95 inferior `+0.00431396 > 0`; Brier final `0.0116768750 > 0.0116746758` (diferença `+0.00000220`, IC95 `[-0.00000546, +0.00000994]`); O/E `0.803992` em `[0.80, 1.25]`. **Rejeição explícita:** o critério 3 exige Brier calibrado não pior e não foi atendido, apesar do ganho de ranking; o baseline `baseline_rfm` é o vencedor do horizonte. Validações do bootstrap: 1.000/1.000 reamostragens válidas, 56.630 clientes.

O teste final continua sendo **um corte mensal** por horizonte; os intervalos de bootstrap refletem incerteza amostral condicionada a esse corte, não variação entre anos ou campanhas.

## 13. Arquivos criados/alterados e saídas locais ignoradas

**Criados nesta fase:**

- `ficamais/modelagem.py` — folds, validação de maturidade/purga, features, agrupamento/one-hot com sentinelas, pipelines, modelos, baselines, métricas, calibração Platt, bootstrap e regra de adoção.
- `scripts/executar_fase2.py` — execução reproduzível dos dois horizontes e geração dos artefatos agregados.
- `tests/test_modelagem.py` — 12 testes sintéticos sem `data/raw/`.
- `tests/test_artefatos_fase2.py` — 4 testes de privacidade/consistência dos artefatos agregados.
- `reports/fase2-recompra-calibrada.md` — este relatório.
- `artifacts/fase2_metricas.csv` — métricas completas por horizonte, fold, candidato e calibração.
- `artifacts/fase2_lift_orcamento.csv` — lift/precisão/recall por orçamento.
- `artifacts/fase2_calibracao.csv` — faixas de calibração do modelo escolhido no teste final.
- `artifacts/fase2_recortes.csv` — recortes obrigatórios do teste final.
- `artifacts/fase2_bootstrap.csv` — resumos do bootstrap pareado.
- `artifacts/fase2_folds.csv` — metadados, contagens e datas máximas de desfecho por fold.
- `artifacts/fase2_resumo.json` — resumo estruturado, decisões, grades, features, versões e checagens.

**Alterados:** `pyproject.toml` (dependência `scikit-learn>=1.9,<1.10`), `requirements.txt` (sincronização da mesma dependência; não usado pelo CI), `artifacts/run_manifest.json` (campos da Fase 2 preservando o histórico da Fase 1), `README.md` (status honesto da Fase 2 e roadmap).

**Saídas locais ignoradas:** `data/raw/` (9 CSVs) e `data/processed/fase1/` (79 arquivos, incluindo os snapshots principais usados como entrada) permanecem ignorados e não versionados; não foi criado `data/processed/fase2/` e **nenhuma predição individual foi gravada**. Nenhum CSV bruto, snapshot, ID individual, texto de review ou segredo foi adicionado aos artefatos versionáveis. O `run_manifest.json` e `fase2_resumo.json` registram `commit_realizado=false`, `push_realizado=false`, `fase3_iniciada=false` e nenhuma predição individual.

## 14. Comandos, códigos de saída, versões e testes

| Comando | Código de saída | Resultado registrado |
|---|---|---|
| `python -m pip install "scikit-learn==1.9.1"` | 0 | dependência compatível com Python >=3.11 instalada no ambiente local; 1.9.1 |
| `python -m pip install -e ".[dev]"` | 0 | instalação editável com dependências de desenvolvimento validada |
| `python scripts/executar_fase2.py` | 0 | horizontes 90 e 180 avaliados separadamente; artefatos agregados e manifesto atualizados; duração ~91 s |
| `pytest -q` | 0 | **91 testes aprovados, 0 falhos, 0 não executados** (75 existentes + 16 novos) |
| `ruff check .` | 0 | `All checks passed!` |

Os 16 testes novos são 12 sintéticos em `tests/test_modelagem.py` (folds/maturidade/purga, pré-processamento só no treino, categoria rara/desconhecida/ausente e predição com categoria nova, baseline suavizado + fallback global, PR-AUC/Brier/lift/precisão/recall conferidos à mão, log loss com epsilon, Platt em `[0,1]` sem usar teste, bootstrap pareado determinístico com seed, regra de adoção com cenários de aceite e rejeição) e 4 em `tests/test_artefatos_fase2.py` (existência dos artefatos, ausência de colunas de ID individual, ausência de tokens 32-hex, registro de dois horizontes/decisões/bootstrap e flags de não commit/push/Fase 3). O `run_manifest.json` registra `testes: {novos: 16, total: 91, aprovados: 91, falhos: 0, nao_executados: 0}`.

Versões registradas em `artifacts/fase2_resumo.json`: `ficamais 0.2.0`, Python `3.15.3`, `numpy 2.5.5`, `pandas 3.1.2`, `scipy 1.18.1`, `scikit-learn 1.9.1`, seed `42`. O CI em Python 3.11/3.13 não foi executado localmente.

## 15. Limitações e leitura honesta

- **Recompra rara:** prevalência de apenas `0,562%` (432/76.845) em 90 dias e `1,183%` (670/56.630) em 180 dias; PR-AUC absoluto é pequeno e poucos positivos tornam calibração e bootstrap sensíveis. O ganho de ranking não deve ser lido como grande ganho absoluto de negócio.
- **Um único corte final por horizonte:** o teste final é o corte de `2018-06-01` (90d) ou `2018-03-01` (180d); não é desempenho universal futuro. A seleção teve 3 folds (90d) e 2 folds (180d); em 180d a vantagem média sobre o RFM foi pequena e não uniforme entre folds. É necessária validação em novos cortes antes de qualquer uso prolongado.
- **Dados históricos 2017–2018:** base Olist histórica, sem dados posteriores, sem variáveis de campanha, exposição, custo ou margem. Portanto não há estimativa de uplift causal, incrementalidade, retorno financeiro ou efeito de incentivo; o lift mede apenas ordenação por probabilidade.
- **Sem campanha randomizada:** nenhuma conclusão causal sobre contatar clientes ou oferecer desconto é possível; as probabilidades são de recompra natural observada, não de resposta a tratamento.
- **Calibração imperfeita:** o Platt melhorou a calibração em 90d, mas em 180d piorou levemente o Brier e deixou O/E global em `0,804`, perto do limite inferior `0,80`; as faixas mostram superprevisão/subprevisão sistemática em trechos da distribuição. Platt foi ajustado em ~106.903 linhas/738 positivos (90d) e ~32.370/514 (180d), com incerteza não desprezível.
- **Recortes pequenos:** `prevalente` tem 293 clientes e 2/5 positivos; `já recorrente` tem 2.304/1.682 clientes. Resultados por recorte são diagnósticos e não devem ser superinterpretados nem usados para regras específicas sem mais dados.
- **Escopo de população:** apenas população principal da Fase 1; a sensibilidade `delivered` (opcional e separada) não foi executada. As conclusões não se estendem automaticamente à população entregue.
- **Features e modelos limitados:** somente features históricas disponíveis nos snapshots; sem dados de produto/categoria, reviews em texto, vendedor ou atendimento; não há categorical de alta cardinalidade nos snapshots principais, embora o tratamento rara/desconhecida/ausente esteja implementado e testado. HGB testou apenas 4 configurações pré-declaradas e não superou a logística; isso não prova que HGB ou outras features não possam funcionar em outro desenho.
- **Bootstrap:** intervalos percentuais condicionados ao corte final e aos dados observados; o código suporta clientes repetidos, mas no teste final cada cliente aparece uma vez. Não substitui validação temporal adicional nem experimento randomizado.
- **Sem modelo final/serialização:** não há modelo treinado em todos os dados, nem serializado para dashboard/produção, conforme escopo; nenhuma predição individual foi persistida. O resultado de 90d é uma adoção metodológica condicionada ao teste temporal observado, não uma garantia de produção.

## 16. Critérios de aceite, um a um

| # | Critério | Status | Evidência |
|---|---|---|---|
| 1 | Manter base `main` sincronizada no commit `662f6e6`, dados locais e 75 testes existentes | Atendido | Verificação inicial no início da fase; nenhum reparo silencioso; 75 testes existentes preservados e aprovados |
| 2 | Executar somente Fase 2, sem commit, push ou Fase 3 | Atendido | Seção 18; `run_manifest` com flags falsas; HEAD permanece `662f6e6` |
| 3 | Folds temporais exatos, maturidade e purga treino/calibração <= corte de teste | Atendido | `validar_folds`/`montar_particao`, tabela da seção 4 e testes de folds/maturidade |
| 4 | Features proibidas excluídas e listadas com motivos | Atendido | Seção 3; 15 usadas e 13 excluídas; nenhum ID/data bruta/futuro como feature |
| 5 | Categóricas agrupadas só no treino com rara/desconhecida explícitas; sem codificação de alvo/SMOTE | Atendido | `AgrupadorCategorias`/`OneHotCategorias`; testes de categoria rara, desconhecida, ausente e predição com categoria nova; `grupo_cliente` tem 2 categorias |
| 6 | Pré-processamento e seleção de features ajustados só no treino; calibrador só na calibração | Atendido | Pipelines novos por candidato/fold; teste de pré-processamento só no treino e teste de Platt sem teste |
| 7 | Quatro baselines obrigatórios com suavização explícita e fallback global | Atendido | `BaselineConstante`, `BaselineSuavizado` com `alpha=50`; teste de fórmula/fallback; seção 5 |
| 8 | No máximo dois modelos, até 6 configurações por modelo/horizonte, seed fixa, sem `class_weight` | Atendido | Logística com 4 `C` e HGB com 4 configurações; seed 42; `class_weight=None`; sem busca aleatória/reamostragem |
| 9 | Métricas pré-declaradas: linhas, clientes, positivos, prevalência, PR-AUC/prev, ROC-AUC, Brier/constante/skill, log loss com epsilon, lift 1/5/10%, calibração global | Atendido | `fase2_metricas.csv`, `fase2_lift_orcamento.csv`, `fase2_calibracao.csv`; teste manual de métricas/lift |
| 10 | Bootstrap pareado por cliente com >=500 reamostragens, seed fixa, IC95 para PR-AUC e Brier | Atendido | 1.000 reamostragens, seed 42, 1.000 válidas em ambos os horizontes; `fase2_bootstrap.csv`; teste determinístico |
| 11 | Regra de adoção por horizonte e decisão explícita | Atendido | 90d: todos os critérios -> modelo adotado; 180d: critério 3 falha -> baseline RFM vence e modelo é rejeitado explicitamente |
| 12 | Recortes obrigatórios de compra única/recorrente e incidente/prevalente no teste final | Atendido | `fase2_recortes.csv` e seção 11; sem superinterpretar fatias pequenas |
| 13 | Testes sintéticos obrigatórios sem `data/raw/` | Atendido | 12 testes em `tests/test_modelagem.py`, sem leitura de `data/raw/` |
| 14 | Artefatos agregados sem IDs/predições individuais; saídas individuais somente em diretório ignorado | Atendido | Nenhuma predição individual gravada; checagem de tokens 32-hex/colunas ID passa; `data/processed/*` ignorado |
| 15 | Relatório, README, manifesto e artefatos agregados completos | Atendido | Este relatório; `README.md` honesto; `artifacts/run_manifest.json` com `fase2`; sete artefatos `fase2_*` |
| 16 | Execução reproduzível e validação local registradas | Atendido | `scripts/executar_fase2.py` exit 0; `pytest -q` exit 0 (91 aprovados, 0 falhos); `ruff check .` exit 0 |
| 17 | Aceite do roadmap: ganho confiável ou baseline publicado com rejeição documentada | Atendido | 90d: ganho confiável pela regra; 180d: baseline RFM publicado/vencedor e rejeição do modelo documentada |
| 18 | Sensibilidade `delivered` opcional | Não executada (opcional) | Deliberadamente separada e fora do escopo mínimo; não atrasou o resultado principal e não é usada para conclusões |

## 17. Status final do Git, diff e checagem de privacidade

Branch/commit verificado ao final: `main...origin/main`, HEAD `662f6e6 feat: conclui coortes, baselines e Kaplan-Meier da Fase 1`.

Saída de `git status -sb`:

```text
## main...origin/main
 M README.md
 M artifacts/run_manifest.json
 M pyproject.toml
 M requirements.txt
?? artifacts/fase2_bootstrap.csv
?? artifacts/fase2_calibracao.csv
?? artifacts/fase2_folds.csv
?? artifacts/fase2_lift_orcamento.csv
?? artifacts/fase2_metricas.csv
?? artifacts/fase2_recortes.csv
?? artifacts/fase2_resumo.json
?? ficamais/modelagem.py
?? reports/fase2-recompra-calibrada.md
?? scripts/executar_fase2.py
?? tests/test_artefatos_fase2.py
?? tests/test_modelagem.py
```

Saída de `git diff --stat` (arquivos rastreados modificados):

```text
 README.md                   |    8 +-
 artifacts/run_manifest.json | 1804 +++++++++++++++++++++++++++++++++++++++++-
 pyproject.toml              |    1 +
 requirements.txt            |    1 +
 4 files changed, 1804 insertions(+), 10 deletions(-)
```

Saídas de checagem de dados: `git status --ignored -s data` mostra `data/raw/` e `data/processed/fase1/` como ignorados (`!!`); `git ls-files data/raw data/processed` retorna somente `data/raw/.gitkeep` e `data/processed/.gitkeep`; `data/processed/fase2/` não existe. Observação: `artifacts/run_manifest.json` aparece com muitas linhas adicionadas porque incorpora o resumo estruturado completo da Fase 2 e preserva os campos históricos da Fase 1.

Checagem de privacidade: os artefatos `fase2_*.csv`/`.json` não contêm colunas de ID individual nem tokens 32-hex (testes `test_artefatos_fase2.py` e validação interna de `executar_fase2.py`); `data/raw/` e `data/processed/` estão ignorados pelo Git e não aparecem como arquivos versionáveis; nenhum texto de review ou segredo foi criado. Nenhuma predição individual existe em `data/processed/fase2/` (diretório não criado).

## 18. Confirmação de não commit, não push e não Fase 3

- **Nenhum commit foi realizado.**
- **Nenhum push foi realizado.**
- **Nenhuma atividade da Fase 3 — nem qualquer módulo condicional posterior (BG/NBD, MBG/NBD, Gamma-Gamma, Cox/hazard, recomendação, incentivo, dashboard) — foi iniciada.**
- O trabalho permanece local e aguarda revisão/aprovação do Pedro antes de qualquer commit ou avanço.
