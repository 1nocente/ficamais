<div align="center">

# 🛍️ FicaMais

### Quem volta, quanto vale e o que oferecer no e-commerce brasileiro

**Motor de retenção e próxima melhor oferta** — da probabilidade de recompra à decisão de gastar ou não com incentivo, com validação temporal, baselines que podem vencer e nenhuma promessa causal sem experimento.

[![CI](https://github.com/1nocente/ficamais/actions/workflows/testes.yml/badge.svg)](https://github.com/1nocente/ficamais/actions/workflows/testes.yml)
![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.13-3776AB?logo=python&logoColor=white)
![Testes](https://img.shields.io/badge/testes-113%20passando-2EA44F)
![Licença](https://img.shields.io/badge/código-MIT-blue)
![Dados](https://img.shields.io/badge/dados-Olist%20CC%20BY--NC--SA%204.0-orange)

</div>

---

## 🎯 O problema

Em marketplace sem assinatura, ninguém cancela. **A pessoa só some.**

Recompra é rara — na base Olist, só **3,12%** dos 96.096 clientes compraram mais de uma vez —, a janela de observação é limitada e quem entrou no fim da base pode simplesmente não ter tido tempo de voltar. Tratar isso como churn comum produz modelo bonito e decisão errada.

O FicaMais responde, cliente a cliente:

1. 🔮 Essa pessoa ainda está "viva" para a loja ou provavelmente já foi embora?
2. 💰 Se voltar, quando tende a voltar e quanto tende a gastar?
3. 🎁 O que faz sentido recomendar para ela?
4. 🎟️ Vale gastar incentivo, ou é melhor não fazer nada?

Não é só um modelo de churn. Não é só um sistema de recomendação. É a **decisão completa de retenção**: quem abordar, com o quê, gastando quanto e como provar que valeu a pena.

## 🧭 Princípios que guiam o projeto

| Princípio | O que significa na prática |
|---|---|
| ⏳ **Sem vazamento temporal** | Features usam só o passado; avaliação em folds temporais com data de corte |
| 🕳️ **Censura explícita** | Cliente sem tempo de observação não vira churn por conveniência |
| 🏆 **Baseline pode vencer** | Regra de adoção pré-declarada; modelo rejeitado fica registrado, não escondido |
| 🎲 **Sem uplift inventado** | Sem randomização, efeito de cupom é premissa de cenário, nunca resultado |
| 🔍 **Reprodutível** | Scripts por fase, artefatos agregados versionados, 113 testes e CI verde |

## 📊 Resultados até aqui

| Fase | Pergunta | Veredito honesto |
|---|---|---|
| **0 · Qualidade** | A base presta? | ✅ 96.096 clientes, 2.997 recompradores, contrato auditado com SHA-256 |
| **1 · Coortes** | Quanto o cliente volta? | 📈 Kaplan-Meier: 1,57% em 30d · 2,17% em 90d · 2,79% em 180d · 3,85% em 365d |
| **2 · Recompra** | Dá para prever quem volta? | ✅ 90d: logística calibrada **adotada** (PR-AUC 0,0195 vs 0,0101) · ❌ 180d: baseline RFM venceu, modelo rejeitado |
| **3 · Valor futuro** | Quanto vale quem volta? | 🏆 Baseline venceu nos dois horizontes sob a regra pré-declarada |
| **4 · Recomendação** | O que oferecer? | 🏆 Repetição venceu: NDCG@10 **0,441** vs 0,278 do SVD |
| **5 · Incentivo** | Cupom se paga? | 🚫 Não: todas as 10 políticas no vermelho no cenário central; melhor precisa de uplift ≥ **32,8%** |

> 💡 O padrão é o ponto: em 3 das 4 fases com modelo candidato, **o baseline transparente venceu** — e o projeto publica isso. Saber quando o modelo complexo não se paga é parte da entrega.

## 🛠️ Stack

<div align="center">

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)
![DuckDB](https://img.shields.io/badge/DuckDB-FFF000?style=for-the-badge&logo=duckdb&logoColor=black)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)
![Ruff](https://img.shields.io/badge/Ruff-D7FF64?style=for-the-badge&logo=ruff&logoColor=black)
![GitHub Actions](https://img.shields.io/badge/GitHub%20Actions-2088FF?style=for-the-badge&logo=githubactions&logoColor=white)

</div>

**Métodos:** coortes com censura · Kaplan-Meier · calibração Platt · bootstrap pareado · shrinkage bayesiano simples · modelo em duas partes · item-item por cosseno · fatoração implícita (TruncatedSVD) · simulação econômica de incentivo · desenho de teste A/B

## 🏗️ Como funciona

```text
Base Olist (local, não versionada)
        │
        ▼
Contrato e qualidade dos dados ──────► Fase 0
        │
        ▼
Coortes mensais com corte e censura ─► Fase 1
        │
        ├──► Recompra calibrada 90/180d ─────► Fase 2
        ├──► Valor futuro esperado ──────────► Fase 3
        ├──► Recomendação de categoria ──────► Fase 4
        │
        ▼
Política de incentivo + desenho A/B ─► Fase 5
        │
        ▼
Dashboard público em português ──────► Fase 6 ✅
```

## 🎯 Segmentos de decisão

| Segmento | Leitura | Ação |
|---|---|---|
| 🟢 **Volta sozinha** | Alta chance de retorno e boa experiência | Recomendação sem incentivo |
| 🟡 **Recuperável e valiosa** | Valor esperado alto, mas esfriou | Oferta direcionada com teto de incentivo |
| 🟠 **Experiência quebrou** | Atraso, frete pesado ou review ruim | Recuperação de serviço antes de desconto |
| 🔴 **Provavelmente foi embora** | Baixa chance ou baixo valor esperado | Não gastar incentivo |

## 📂 Estrutura do repositório

```text
ficamais/
├── app.py                  # app Streamlit inicial
├── ficamais/               # pacote Python
│   ├── coortes.py          # coorte, desfecho e censura
│   ├── dados.py            # contrato dos arquivos Olist
│   ├── experimento.py      # tamanho de amostra e desenho A/B
│   ├── incentivo.py        # políticas de cupom e economia (Fase 5)
│   ├── metricas.py         # ranking, Brier e calibração
│   ├── politica.py         # segmentos, emissão/resgate e orçamento
│   ├── recomendacao.py     # baselines e candidatos de recomendação
│   ├── rfm.py              # resumo BTYD/RFM
│   └── temporal.py         # disponibilidade, janelas e sobreposição
├── sql/                    # consultas DuckDB versionadas
├── scripts/                # execução reproduzível de cada fase
├── artifacts/              # resultados agregados versionados (sem IDs)
├── reports/                # relatório em português de cada fase
├── docs/                   # manual, metodologia, dicionário e roadmap
├── tests/                  # 113 testes automatizados
└── data/README.md          # como obter a base sem versioná-la
```

## 🚀 Como rodar

Requer Python 3.11 ou superior.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Git Bash:           source .venv/Scripts/activate
python -m pip install -e ".[dev,app]"
pytest -q
streamlit run app.py
```

Para checar se os arquivos da Olist estão no lugar esperado:

```bash
python scripts/preparar_dados.py
```

Os CSVs ficam em `data/raw/` e **não são versionados** neste repositório.

## 🗺️ Roadmap

- [x] **Fase 0** — qualidade e contrato dos dados Olist
- [x] **Fase 1** — coortes mensais, censura, baselines e Kaplan-Meier
- [x] **Fase 2** — recompra calibrada 90/180d contra baselines
- [x] **Fase 3** — valor futuro esperado com shrinkage
- [x] **Fase 4** — recomendação de categoria contra baselines
- [x] **Fase 5** — política de incentivo simulada e desenho de teste A/B
- [x] **Fase 6** — dashboard público, relatório e comunicação ✓
- [x] **Fase 7** — site estático + Streamlit visual (paleta, tipografia, animações) ✅

### 🚀 Deploy do Site (Vercel)

O site estático em `site/` é pronto para deploy gratuito no Vercel:

1. **Instale a Vercel CLI** (opcional, ou use web UI):
   ```bash
   npm install -g vercel
   ```

2. **Deploy**:
   ```bash
   cd site
   vercel --confirm
   ```
   ou via GitHub: conecte o repositório e configure o diretório `site/` como saída.

3. **Domínio personalizado**: Vercel fornece um domínio `your-project.vercel.app` automaticamente.

O manual completo, com decisões, aceite por fase, artefatos e auditoria, está em [`docs/manual-execucao.md`](docs/manual-execucao.md). Cada fase tem relatório próprio em [`reports/`](reports/).

## ⚠️ Status honesto

Ainda **não** há modelo final serializado para produção nem dashboard publicado. Os números do app inicial são ilustrativos e estão rotulados como exemplo. Survival/BTYD, produto/vendedor e NLP foram avaliados como condicionais e não executados — a decisão está registrada nos relatórios.

## 📜 Dados e licença

A fonte é a **Brazilian E-Commerce Public Dataset by Olist**, publicada no Kaggle sob **CC BY-NC-SA 4.0**. Uso em portfólio não comercial, com atribuição; a base bruta não é redistribuída aqui.

Identificador correto da pessoa: `customer_unique_id`. O campo `customer_id` muda por pedido e não deve ser usado como cliente ao longo do tempo.

Código sob licença **MIT** — que não se aplica à base Olist.

---

<div align="center">

Feito por **[Pedro Inocente](https://github.com/1nocente)** · Ciência de Dados na FIAP · Monitoramento NOC

*Quem volta, quanto vale, o que oferecer — e quando não gastar nada.*

</div>
