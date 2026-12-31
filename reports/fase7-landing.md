# Fase 7 — Landing page e polimento visual

## Pergunta
Como apresentar o FicaMais para quem não vai clonar o repositório, sem inventar número e sem custo?

## Decisão
Site estático em `site/` (HTML, CSS e JavaScript puros, sem build), hospedável gratuitamente na Vercel com o diretório raiz apontado para `site/`. Todos os números vêm de `site/dados.json`, gerado por `scripts/gerar_dados_site.py` somente a partir dos artefatos agregados das Fases 0, 1, 2, 4, 5 e da camada SQL. O Streamlit continua como exploração, com o mesmo tema visual.

## Números exibidos
- 96.096 clientes únicos e 3,12% de recompra bruta (Fase 0).
- Kaplan-Meier: 1,57% / 2,17% / 2,79% / 3,85% em 30/90/180/365 dias (Fase 1).
- 90 dias: modelo adotado. 180 dias: baseline venceu (Fase 2).
- Recomendação: repetição com NDCG@10 0,441 contra 0,278 do SVD (Fase 4).
- Incentivo: nenhuma política aprovada sem teste A/B; uplift mínimo de 32,8% (Fase 5).
- SQL DuckDB: 98.207 pedidos e 94.990 clientes únicos na tabela fato (Fase 6).

## Limitações
- A página é comunicação, não análise: cada número remete ao relatório da fase correspondente.
- A conferência visual final é humana, em desktop e celular, antes e depois do deploy.
- O deploy na Vercel depende da conta do Pedro; nenhum endereço é prometido antes de existir.
