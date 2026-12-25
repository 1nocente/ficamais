# Dicionário de dados planejado

## Grãos principais

| Tabela | Grão | Uso no FicaMais |
|---|---|---|
| orders | um pedido | status, datas, entrega e atraso |
| customers | um `customer_id` por pedido | ponte para `customer_unique_id`, cidade e UF |
| order_items | um item do pedido | produto, vendedor, preço e frete |
| payments | um pagamento do pedido | tipo, parcelas e valor |
| reviews | uma avaliação do pedido | nota, texto e data da avaliação |
| products | um produto | categoria e atributos |
| sellers | um vendedor | localização do vendedor |
| geolocation | amostras por prefixo de CEP | distância aproximada cliente-vendedor |
| category_translation | uma categoria | nome em inglês, se necessário |

## Campos derivados centrais

| Campo | Definição |
|---|---|
| `customer_unique_id` | pessoa ao longo do tempo |
| `data_corte` | instante a partir do qual o futuro é observado |
| `pedidos_historico` | pedidos válidos antes do corte |
| `dias_desde_ultima_compra` | recência em relação ao corte |
| `tempo_observado_dias` | dias entre primeira compra e corte |
| `recomprou_90d` / `recomprou_180d` | desfecho na janela futura |
| `censurado` | janela incompleta e nenhuma recompra observada |
| `frequency` | compras repetidas, excluindo a primeira |
| `recency` | dias entre primeira e última compra |
| `T` | dias entre primeira compra e corte |
| `monetary_value` | valor médio das compras repetidas |
| `probabilidade_vivo` | atividade latente estimada, separada da recompra |
| `probabilidade_natural` (`p0`) | chance de recompra sem ação no horizonte |
| `delta` | incremento hipotético de probabilidade na simulação |
| `contribuicao_por_recompra` | contribuição econômica assumida, não faturamento |
| `custo_esperado` | custo médio esperado da ação |
| `exposicao_maxima` | compromisso máximo se o incentivo for resgatado |
| `clv_esperado` | valor futuro esperado no horizonte definido |
| `segmento_retencao` | decisão operacional recomendada |

## Armadilhas conhecidas

- `customer_id` muda por pedido.
- Review só vira feature depois da data de criação da avaliação.
- Entrega e atraso da compra futura não podem prever o passado.
- Pedido cancelado/indisponível não é compra válida na definição principal.
- Geolocalização é aproximada por prefixo de CEP.
- A base não tem navegação, campanha randomizada nem custo/margem real da empresa.
