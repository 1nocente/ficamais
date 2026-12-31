# Fase 6 — Dashboard público e camada SQL

## O que foi entregue

Dashboard Streamlit em português (`app.py`, 5 abas: visão geral, recompra e Kaplan-Meier, valor e recomendação, políticas de incentivo e camada SQL) lendo **somente artefatos agregados** das Fases 1 a 5 e da camada SQL. Nenhum dado bruto, nenhum ID de cliente e nenhum número fora dos artefatos.

Camada SQL com DuckDB em `sql/`:

- `01_fato_pedidos.sql` — fato de pedidos elegíveis; itens e pagamentos agregados por pedido antes do join, sem multiplicar receita; `customer_unique_id` como pessoa.
- `02_coortes_mensais.sql` — snapshots mensais com data de corte, frequência e recência na janela de 180 dias anterior ao corte, desfecho de recompra em 90/180 dias e censura explícita pela janela completa de observação. Só entram clientes com pelo menos um pedido no histórico.
- `03_resumo_recompra.sql` — recompra em 180 dias por grupo de frequência no corte de 2018-03-01.

`scripts/executar_sql.py` gera `artifacts/sql_resumo.json` **somente com agregados** (contagens, somas, médias, taxas): 4,2 KB, sem IDs nem linhas individuais.

## Números da camada SQL

Fato de pedidos: 98.207 pedidos elegíveis de 94.990 clientes, receita paga total de R$ 15.739.137,01, ticket médio de R$ 160,26.

Resumo de recompra no corte de 2018-03-01 (histórico de 180 dias, desfecho de 180 dias):

| Grupo | Clientes | Recompras | Taxa | Ticket médio histórico |
|---|---:|---:|---:|---:|
| 1 compra | 33.816 | 421 | 1,25% | R$ 157,45 |
| 2 compras | 757 | 28 | 3,70% | R$ 148,10 |
| 3+ compras | 40 | 12 | 30,00% | R$ 128,29 |

A população aqui difere da Fase 5 porque a janela de histórico é de 180 dias antes do corte; os dois números não são diretamente comparáveis e o relatório da Fase 5 continua sendo a referência da decisão de incentivo.

## Validação

- 113 testes passando (`pytest -q`), incluindo `tests/test_sql_duckdb.py` com base sintética (fato sem multiplicar receita e resumo agregado sem IDs) e `tests/test_app_dados.py`.
- `ruff check .` limpo.
- DuckDB declarado no `pyproject.toml`, então o CI instala a mesma dependência.

## Limites

O dashboard não faz previsão em tempo real nem tem modelo serializado: exibe resultados pré-computados e auditáveis. A simulação de incentivo continua sob premissas, sem efeito causal, e nenhuma política foi aprovada para produção sem teste A/B. A experiência visual caprichada é a Fase 7.
