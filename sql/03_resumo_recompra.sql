-- Consulta 03: Resumo de recompra por grupo de frequência
-- Calcula taxa de recompra e ticket médio por grupo (1, 2, 3+ compras)
-- Baseada no snapshot do corte 2018-03-01 com janela de 180 dias

WITH snapshot AS (
    -- Usa a consulta 02 filtrada para o corte final
    SELECT * FROM (
        -- Recriamos a consulta 02 aqui para standalone
        WITH fato_pedidos AS (
            WITH itens_agregados AS (
                SELECT order_id, SUM(price) as valor_mercadorias, SUM(freight_value) as valor_frete
                FROM read_csv_auto('{data_raw}/olist_order_items_dataset.csv') GROUP BY order_id
            ),
            pagamentos_agregados AS (
                SELECT order_id, SUM(payment_value) as valor_pago
                FROM read_csv_auto('{data_raw}/olist_order_payments_dataset.csv') GROUP BY order_id
            ),
            pedidos_base AS (
                SELECT order_id, customer_id, order_status, CAST(order_purchase_timestamp AS TIMESTAMP) as data_pedido
                FROM read_csv_auto('{data_raw}/olist_orders_dataset.csv')
                WHERE order_status NOT IN ('canceled', 'unavailable')
            ),
            clientes AS (
                SELECT customer_id, customer_unique_id
                FROM read_csv_auto('{data_raw}/olist_customers_dataset.csv')
            )
            SELECT p.order_id, c.customer_unique_id, p.data_pedido,
                   COALESCE(i.valor_mercadorias, 0) as valor_mercadorias,
                   COALESCE(i.valor_frete, 0) as valor_frete,
                   COALESCE(pa.valor_pago, 0) as valor_pago
            FROM pedidos_base p
            JOIN clientes c ON p.customer_id = c.customer_id
            LEFT JOIN itens_agregados i ON p.order_id = i.order_id
            LEFT JOIN pagamentos_agregados pa ON p.order_id = pa.order_id
        ),
        cortes AS (
            SELECT CAST(d AS DATE) as data_corte
            FROM UNNEST(GENERATE_SERIES(
                CAST('2017-02-01' AS DATE),
                CAST('2018-08-01' AS DATE),
                INTERVAL '1 MONTH'
            )) AS t(d)
        ),
        historico AS (
            SELECT
                f.customer_unique_id,
                cor.data_corte,
                COUNT(*) FILTER (
                    WHERE f.data_pedido >= cor.data_corte - INTERVAL '180 DAY'
                    AND f.data_pedido < cor.data_corte
                ) as pedidos_historico,
                SUM(f.valor_pago) FILTER (
                    WHERE f.data_pedido >= cor.data_corte - INTERVAL '180 DAY'
                    AND f.data_pedido < cor.data_corte
                ) as valor_pago_historico,
                MIN(cor.data_corte - f.data_pedido) FILTER (
                    WHERE f.data_pedido < cor.data_corte
                ) as recencia_dias,
                cor.data_corte - MIN(f.data_pedido) as tenure_dias,
                MAX(CASE WHEN f.data_pedido < CAST('2017-01-01' AS DATE) THEN 1 ELSE 0 END) as tem_historico_antes_2017
            FROM fato_pedidos f
            JOIN cortes cor ON f.data_pedido < cor.data_corte + INTERVAL '180 DAY'
            GROUP BY f.customer_unique_id, cor.data_corte
        ),
        desfecho AS (
            SELECT
                f.customer_unique_id,
                cor.data_corte,
                MAX(CASE
                    WHEN f.data_pedido >= cor.data_corte
                    AND f.data_pedido < cor.data_corte + INTERVAL '90 DAY'
                    THEN 1 ELSE 0 END) as recompra_90d,
                MAX(CASE
                    WHEN f.data_pedido >= cor.data_corte
                    AND f.data_pedido < cor.data_corte + INTERVAL '180 DAY'
                    THEN 1 ELSE 0 END) as recompra_180d,
                MIN(CASE
                    WHEN f.data_pedido >= cor.data_corte
                    THEN f.data_pedido - cor.data_corte
                    ELSE NULL END) as tempo_ate_recompra_dias
            FROM fato_pedidos f
            JOIN cortes cor ON f.data_pedido < cor.data_corte + INTERVAL '180 DAY'
            GROUP BY f.customer_unique_id, cor.data_corte
        ),
        censura AS (
            SELECT
                h.customer_unique_id,
                h.data_corte,
                CASE WHEN h.data_corte + INTERVAL '90 DAY' <= CAST('2018-09-01' AS DATE) THEN 1 ELSE 0 END as janela_90d_completa,
                CASE WHEN h.data_corte + INTERVAL '180 DAY' <= CAST('2018-09-01' AS DATE) THEN 1 ELSE 0 END as janela_180d_completa
            FROM historico h
        )
        SELECT
            h.customer_unique_id,
            h.data_corte,
            h.pedidos_historico,
            h.valor_pago_historico,
            d.recompra_180d,
            CASE
                WHEN h.pedidos_historico <= 1 THEN '1'
                WHEN h.pedidos_historico = 2 THEN '2'
                ELSE '3+' END as grupo_freq
        FROM historico h
        JOIN desfecho d ON h.customer_unique_id = d.customer_unique_id AND h.data_corte = d.data_corte
        JOIN censura c ON h.customer_unique_id = c.customer_unique_id AND h.data_corte = c.data_corte
        WHERE c.janela_180d_completa = 1 AND h.pedidos_historico >= 1
    ) WHERE data_corte = CAST('2018-03-01' AS DATE)
)
SELECT
    grupo_freq,
    COUNT(*) as n_clientes,
    SUM(recompra_180d) as n_recompras,
    ROUND(100.0 * SUM(recompra_180d) / COUNT(*), 4) as taxa_recompra_pct,
    ROUND(AVG(valor_pago_historico / NULLIF(pedidos_historico, 0)), 2) as ticket_medio_historico
FROM snapshot
GROUP BY grupo_freq
ORDER BY grupo_freq;
