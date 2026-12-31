# Fase 5 — Política de incentivo simulada e desenho de teste A/B

> Simulação sob premissas declaradas. Sem randomização, **não há estimativa de uplift real**: o efeito do cupom entra como hipótese de cenário, nunca como resultado medido.

## População e bases sem vazamento

- População final: **56.630 clientes** no corte de **2018-03-01**, com leitura de 180 dias para frente.
- Taxa de recompra de 180 dias na população final: **1,18%**.
- Probabilidade base `p0` por grupo de frequência histórica, estimada no snapshot maduro de **2017-09-01** (janela de 180 dias encerrada antes do corte final), com suavização alpha=50 em direção à prevalência do treino:
  - 1 compra: **1,52%**
  - 2 compras: **3,94%**
  - 3+ compras: **7,02%**
- Valor condicional: ticket histórico do cliente com shrinkage alpha=2 em direção ao ticket médio do treino, **R$ 159,23**.

## Políticas comparadas

Dez políticas sobre a mesma população e o mesmo cenário: top 1%, 5% e 10% por valor esperado (`p0 × valor condicional`), top 1%, 5% e 10% só por probabilidade, seleção aleatória com seed 42 nas mesmas frações e ofertar para todos. A seleção aleatória é o controle que mostra se segmentar adianta alguma coisa.

## Economia do cenário central

Margem de 20%, cupom de R$ 20 e uplift relativo assumido de 25%. O cupom só custa se o cliente comprar, inclusive quem compraria sem a oferta. Lucro incremental = margem × receita incremental esperada − custo esperado do cupom.

| Política | Ofertados | Compras incrementais | Receita incremental | Custo do cupom | Lucro | Lucro/ofertado | ROI do cupom |
|---|---:|---:|---:|---:|---:|---:|---:|
| valor_esperado_top1pct | 566 | 4,10 | R$ 1.663,02 | R$ 410,42 | **−R$ 77,81** | −R$ 0,14 | −0,19 |
| probabilidade_top1pct | 566 | 6,55 | R$ 1.005,15 | R$ 655,03 | **−R$ 454,00** | −R$ 0,80 | −0,69 |
| aleatoria_top1pct | 566 | 2,26 | R$ 367,31 | R$ 226,47 | **−R$ 153,01** | −R$ 0,27 | −0,68 |
| valor_esperado_top5pct | 2.832 | 18,68 | R$ 5.011,40 | R$ 1.867,77 | **−R$ 865,49** | −R$ 0,31 | −0,46 |
| probabilidade_top5pct | 2.832 | 21,92 | R$ 3.364,55 | R$ 2.192,22 | **−R$ 1.519,31** | −R$ 0,54 | −0,69 |
| aleatoria_top5pct | 2.832 | 11,38 | R$ 1.812,85 | R$ 1.137,81 | **−R$ 775,24** | −R$ 0,27 | −0,68 |
| valor_esperado_top10pct | 5.663 | 32,71 | R$ 7.830,87 | R$ 3.271,15 | **−R$ 1.704,98** | −R$ 0,30 | −0,52 |
| probabilidade_top10pct | 5.663 | 32,71 | R$ 5.086,05 | R$ 3.271,15 | **−R$ 2.253,94** | −R$ 0,40 | −0,69 |
| aleatoria_top10pct | 5.663 | 22,63 | R$ 3.605,59 | R$ 2.262,50 | **−R$ 1.541,38** | −R$ 0,27 | −0,68 |
| todos | 56.630 | 226,95 | R$ 35.957,16 | R$ 22.695,29 | **−R$ 15.503,86** | −R$ 0,27 | −0,68 |

**Todas as 10 políticas geram lucro esperado negativo no cenário central.** Segmentar por valor esperado perde menos que segmentar por probabilidade ou aleatoriamente na mesma fração de oferta, mas ainda não se paga sob essas premissas. A grade completa de sensibilidade — margens de 10/20/30%, cupons de R$ 10/20/30 e uplifts assumidos de 10/25/50%, 90 cenários — está em `artifacts/fase5_sensibilidade.csv`.

## Uplift mínimo viável

Uplift relativo que o cupom precisaria gerar para o lucro empatar em zero, no cenário central:

| Política | Uplift mínimo |
|---|---:|
| valor_esperado_top1pct | **32,8%** |
| valor_esperado_top5pct | 59,4% |
| valor_esperado_top10pct | 71,7% |
| aleatoria_top1pct | 160,8% |
| aleatoria_top5pct | 168,6% |
| aleatoria_top10pct | 168,5% |
| probabilidade_top1pct | 187,1% |
| probabilidade_top5pct | 187,0% |
| probabilidade_top10pct | 180,2% |
| todos | 171,1% |

Só a segmentação por valor esperado nos top 1% tem um limiar plausível de testar. As demais exigiriam que o cupom mais que dobrasse a recompra, o que não é uma hipótese razoável para desconto de R$ 20.

## Desenho do teste A/B

Unidade de randomização: cliente. Janela de leitura: 180 dias. Métrica primária: recompra; secundárias: receita e lucro incremental. Leitura só ao fim da janela, sem espiar o resultado no meio. Tamanho de amostra pela aproximação normal para duas proporções, alpha 0,05 bilateral e poder 0,80, sobre a taxa base de 1,18%:

| Delta | Uplift relativo | Clientes por braço | Total |
|---:|---:|---:|---:|
| +0,1 pp | 8,5% | 191.184 | 382.368 |
| +0,2 pp | 16,9% | 49.708 | 99.416 |
| +0,3 pp | 25,4% | 22.942 | **45.884** |
| +0,5 pp | 42,3% | 8.869 | **17.738** |

A população de 56.630 clientes comporta detectar delta a partir de **+0,3 ponto percentual**; efeitos menores exigiriam acumular clientes em vários períodos. Como o uplift mínimo viável da melhor política é 32,8% relativo, cerca de +0,39 pp sobre a taxa base, um teste dimensionado para +0,3 pp é o desenho coerente.

## Decisão

**Nenhuma política aprovada para produção sem teste A/B.** Sob as premissas centrais, dar cupom perde dinheiro em todas as segmentações; a única candidata a experimento é valor esperado top 1%, e só se houver disposição para medir um uplift de pelo menos 32,8%. Custos de marketing e operação, não incluídos aqui, só piorariam o resultado.

## Arquivos

- `ficamais/incentivo.py` — cálculo das políticas e do tamanho de amostra
- `scripts/executar_fase5.py` — execução reproduzível
- `artifacts/fase5_resumo.json` — cenário central e desenho A/B
- `artifacts/fase5_sensibilidade.csv` — grade de 90 cenários
- `artifacts/fase5_tamanho_amostra_ab.csv` — tamanhos de amostra
- `tests/test_incentivo_fase5.py` — testes da economia e do A/B
