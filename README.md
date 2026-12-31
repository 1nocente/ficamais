# FicaMais — quem volta, quanto vale e o que oferecer

> Motor de retenção e próxima melhor oferta para e-commerce brasileiro.

O FicaMais responde, cliente a cliente:

1. Essa pessoa ainda está “viva” para a loja ou provavelmente já foi embora?
2. Se voltar, quando tende a voltar e quanto tende a gastar?
3. O que faz sentido recomendar para ela?
4. Vale gastar incentivo, ou é melhor não fazer nada?

Não é só um modelo de churn. Não é só um sistema de recomendação. É a decisão completa de retenção: **quem abordar, com o quê, gastando quanto e como provar que valeu a pena**.

## Status honesto

**Scaffold v0.2.** O plano externo de execução foi mesclado como manual metodológico. Já existem estrutura simples, contratos de dados, agregações sem multiplicar receita, funções temporais/coorte/censura, resumo BTYD/RFM, métricas de ranking/calibração, economia de incentivo por emissão/resgate, desenho de teste A/B, testes e app inicial.

**Fase 0 concluída:** fonte, contrato e qualidade dos dados Olist auditados com hashes SHA-256.

**Fase 1 concluída:** preparação da tabela fato, snapshots mensais com censura, baselines de recompra, Kaplan-Meier puro e sensibilidade delivered executados com dados reais da Olist. Artefatos agregados em `artifacts/` e relatório em `reports/fase1-coortes-baselines.md`. Bases individuais ficam apenas em `data/processed/fase1/` (ignorado pelo Git).

**Fase 2 avaliada (recompra calibrada, 90 e 180 dias):** modelos candidatos foram comparados aos baselines da Fase 1 em folds temporais, com calibração Platt fora do tempo. No horizonte de **90 dias**, a regressão logística regularizada calibrada (`logistica_C_0.01`) atendeu à regra pré-declarada de adoção frente ao baseline de frequência. No horizonte de **180 dias**, o baseline RFM venceu e o modelo foi rejeitado explicitamente (Brier calibrado levemente pior que o baseline). Relatório detalhado em `reports/fase2-recompra-calibrada.md`; artefatos agregados em `artifacts/fase2_*` e `artifacts/run_manifest.json`.

**Fase 3 avaliada (valor futuro esperado, 90 e 180 dias):** alvo `valor_futuro_esperado` calculado sobre `fato_pedidos.pkl.gz` (soma de `valor_pago` em `(corte, corte + horizonte]` para pedidos elegíveis). Quatro baselines transparentes com shrinkage (alpha=50): média global, RFM, frequência (1/2/3+), ticket histórico com shrinkage em direção à média global multiplicada pela taxa de recompra do treino. Modelo duas-partes: P(recompra) × E[valor | recompra] — Parte 1 reusa Fase 2 (90d: logística C=0.01 + Platt; 180d: baseline RFM), Parte 2 estima ticket do cliente com shrinkage em direção ao ticket condicional do treino, multiplicado pelos pedidos futuros esperados dado recompra. Regressão direta: HistGradientBoostingRegressor (4 configs, max 4 por horizonte; Ridge removido por escala absurda não corrigível). Métricas: MAE, RMSE, O/E global e por decil de previsão, Revenue Capture em 1%/5%/10%, Spearman. Bootstrap pareado (1000, seed 42) por cliente. Regra pré-declarada de adoção: 4 critérios (captura top 5% de seleção, captura final top 5% com IC95 inf > 0, MAE final <= baseline, O/E final em [0,80; 1,25]). **90 dias: baseline_frequencia vence** (falha só o critério 2, IC da captura final inclui zero; correlacao freq×ticket = 0.011). **180 dias: baseline RFM vence** (falham os critérios 2 e 3, MAE final não menor e captura final top 5% não maior com significância; correlacao freq×ticket = -0.003). Relatório detalhado em `reports/fase3-valor-futuro.md`; artefatos agregados em `artifacts/fase3_*`. Prevalências finais: 90d = 0.56%, 180d = 1.18%.

**Fase 4 avaliada (recomendação de categoria, 180 dias):** baselines de popularidade, repetição e transição contra item-item por cosseno e fatoração implícita (TruncatedSVD), nos folds temporais de 180 dias, com escolha só na seleção e bootstrap pareado no final. **Baseline de repetição venceu** (NDCG@10 final 0,441 e Recall@10 0,680); o melhor candidato, fatoração SVD, ficou em 0,278/0,329 e foi rejeitado pelos critérios pré-declarados. Relatório em `reports/fase4-recomendacao-categoria.md`; artefatos em `artifacts/fase4_*`.

**Fase 5 avaliada (política de incentivo simulada e desenho A/B):** simulação econômica sob 90 cenários de sensibilidade (margens 10/20/30%, cupons R$ 10/20/30, uplifts 10/25/50%) e cálculo de tamanho de amostra para teste A/B. No cenário central (margem 20%, cupom R$ 20, uplift 25%), **todas as 10 políticas de incentivo geram lucro esperado negativo** (a melhor, segmentar por valor esperado nos top 1%, perde R$ 0,14 por cupom ofertado). O uplift mínimo viável para zerar o prejuízo na melhor política é de 32,8%. Para detectar um delta de +0,1pp na taxa de recompra (1,18%), seriam necessários 382.368 clientes no total (6,7× a população disponível de 56.630). Decisão: **nenhuma política aprovada para produção sem teste A/B prévio**. Relatório em `reports/fase5-politica-incentivo.md`; artefatos em `artifacts/fase5_*`.

Ainda **não** há modelo final serializado para produção ou dashboard publicado. Os números exibidos no app inicial são ilustrativos e estão rotulados como exemplo.

## Por que este problema é difícil

Em marketplace sem assinatura, ninguém cancela. A pessoa só some. Recompra é rara, a janela de observação é limitada e quem entrou no fim da base pode simplesmente não ter tido tempo de voltar.

Por isso o projeto trata explicitamente:

- **data de corte**: features usam só o passado;
- **censura**: cliente sem tempo suficiente de observação não vira churn por conveniência;
- **churn silencioso**: probabilidade de ainda estar ativo, não só classe binária;
- **CLV calibrado**: frequência e valor futuros com erro em holdout temporal;
- **cold start**: cliente de uma compra só é o caso principal;
- **decisão econômica**: incentivo tem custo, margem, orçamento e teto;
- **experimentação**: sem campanha randomizada, não há promessa de uplift causal.

## Arquitetura planejada

```text
Base Olist (local, não versionada)
        |
        v
Contrato e qualidade dos dados
        |
        v
Coortes mensais com data de corte e censura
        |
        +--> BG/NBD vs MBG/NBD: vivo e frequência futura
        +--> Survival/hazard: tempo até a próxima compra
        +--> Gamma-Gamma + shrinkage: valor e CLV
        +--> Recomendação: categoria, produto e vendedor
        +--> Experiência: entrega, frete, review e sentimento
        |
        v
Política de retenção por segmento
        |
        v
Simulação econômica + desenho de teste A/B
        |
        v
Dashboard público em português
```

## Segmentos de decisão

| Segmento | Leitura | Ação |
|---|---|---|
| Volta sozinha | Alta chance de retorno e boa experiência | Recomendação sem incentivo |
| Recuperável e valiosa | Valor esperado alto, mas esfriou | Oferta direcionada com teto de incentivo |
| Experiência quebrou | Atraso, frete pesado ou review ruim | Recuperação de serviço antes de desconto |
| Provavelmente foi embora | Baixa chance ou baixo valor esperado | Não gastar incentivo |

## Estrutura do repositório

```text
ficamais/
├── app.py                         # app Streamlit inicial
├── ficamais/                      # pacote Python
│   ├── coortes.py                 # coorte, desfecho e censura
│   ├── dados.py                   # contrato dos arquivos Olist
│   ├── experimento.py             # tamanho de amostra e desenho A/B
│   ├── metricas.py                # ranking, Brier e calibração
│   ├── politica.py                # segmentos, emissão/resgate e orçamento
│   ├── temporal.py                # disponibilidade, janelas e sobreposição
│   ├── recomendacao.py            # baselines de recomendação
│   └── rfm.py                     # resumo BTYD/RFM
├── docs/                          # manual, metodologia, dicionário e roadmap
├── scripts/preparar_dados.py      # checagem dos arquivos locais
├── tests/                         # testes automatizados
└── data/README.md                 # como obter a base sem versioná-la
```

## Como rodar

Requer Python 3.11 ou superior.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Git Bash: source .venv/Scripts/activate
python -m pip install -e ".[dev,app]"
pytest -q
streamlit run app.py
```

Para checar se os arquivos da Olist estão no lugar esperado:

```bash
python scripts/preparar_dados.py
```

Os CSVs devem ficar em `data/raw/`. Eles não são versionados neste repositório.

## Dados e licença

A fonte planejada é a **Brazilian E-Commerce Public Dataset by Olist**, publicada no Kaggle sob **CC BY-NC-SA 4.0**. O uso aqui é portfólio não comercial, com atribuição. A base bruta não é redistribuída neste repositório.

Identificador correto da pessoa: `customer_unique_id`. O campo `customer_id` muda por pedido e não deve ser usado como cliente ao longo do tempo.

## Roadmap

- [x] Scaffold v0.2 com manual de execução mesclado
- [x] Fase 0 — baixar a base, reconciliar contagens e relatório de qualidade
- [x] Fase 1 — preparação, coortes mensais, baselines RFM e Kaplan-Meier
- [x] Fase 2 — recompra calibrada avaliada em 90 e 180 dias contra baselines (90 dias: modelo adotado; 180 dias: baseline RFM venceu); survival/BTYD condicionais não executados
- [x] Fase 3 — valor futuro esperado com shrinkage vs baselines transparentes; duas-partes (prob recompra Fase 2 × gasto condicional com shrinkage) e regressão direta (HistGradientBoostingRegressor 4 configs; Ridge removido por escala absurda); bootstrap pareado; regra de adoção com 4 critérios (90d: baseline_frequencia vence, falha no critério 2; 180d: baseline RFM vence, falham critérios 2 e 3)
- [x] Fase 4 — recomendação de categoria avaliada contra baselines (repetição venceu; item-item e fatoração SVD rejeitados); produto/vendedor/NLP condicionais não executados
- [x] Fase 5 — política de incentivo simulada: sensibilidade (90 cenários), tamanho de amostra A/B, decisão honesta (todas as políticas geram lucro negativo no cenário central); nenhuma aprovação para produção sem teste A/B
- [ ] Fase 6 — dashboard público, relatório e comunicação

O manual completo, com decisões, aceite por fase, artefatos e auditoria, está em `docs/manual-execucao.md`.

## Licença do código

MIT. A licença do código não se aplica à base Olist, que mantém CC BY-NC-SA 4.0.
