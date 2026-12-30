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

Ainda **não** há modelo final serializado para produção, CLV, recomendação, política de incentivo, dashboard publicado ou Fase 3. Os números exibidos no app inicial são ilustrativos e estão rotulados como exemplo.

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
- [ ] Fase 3 — valor futuro com shrinkage; Gamma-Gamma condicional
- [ ] Fase 4 — recomendação de categoria; produto/vendedor/NLP condicionais
- [ ] Fase 5 — política de incentivo, sensibilidade econômica e teste A/B
- [ ] Fase 6 — dashboard público, relatório e comunicação

O manual completo, com decisões, aceite por fase, artefatos e auditoria, está em `docs/manual-execucao.md`.

## Licença do código

MIT. A licença do código não se aplica à base Olist, que mantém CC BY-NC-SA 4.0.
