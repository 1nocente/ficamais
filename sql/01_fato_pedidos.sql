-- Consulta 01: Fato de pedidos elegíveis
-- Joins entre pedidos, clientes, itens e pagamentos sem multiplicar receita.
-- Itens e pagamentos são agregados por pedido antes do join.
-- Consideramos customer_unique_id como a identidade real da pessoa.

WITH itens_agregados AS (
    -- Soma o valor dos produtos e frete por pedido
    SELECT
        order_id,
        SUM(price) as valor_mercadorias,
        SUM(freight_value) as valor_frete
    FROM read_csv_auto('{data_raw}/olist_order_items_dataset.csv')
    GROUP BY order_id
),
pagamentos_agregados AS (
    -- Soma todos os pagamentos realizados para o pedido
    SELECT
        order_id,
        SUM(payment_value) as valor_pago
    FROM read_csv_auto('{data_raw}/olist_order_payments_dataset.csv')
    GROUP BY order_id
),
pedidos_base AS (
    -- Seleciona pedidos não cancelados/indisponíveis
    SELECT
        order_id,
        customer_id,
        order_status,
        order_purchase_timestamp
    FROM read_csv_auto('{data_raw}/olist_orders_dataset.csv')
    WHERE order_status NOT IN ('canceled', 'unavailable')
),
clientes AS (
    -- Mapeia customer_id para customer_unique_id
    SELECT
        customer_id,
        customer_unique_id
    FROM read_csv_auto('{data_raw}/olist_customers_dataset.csv')
)
SELECT
    p.order_id,
    c.customer_unique_id,
    p.order_status,
    CAST(p.order_purchase_timestamp AS TIMESTAMP) as data_pedido,
    COALESCE(i.valor_mercadorias, 0) as valor_mercadorias,
    COALESCE(i.valor_frete, 0) as valor_frete,
    COALESCE(pa.valor_pago, 0) as valor_pago
FROM pedidos_base p
JOIN clientes c ON p.customer_id = c.customer_id
LEFT JOIN itens_agregados i ON p.order_id = i.order_id
LEFT JOIN pagamentos_agregados pa ON p.order_id = pa.order_id;
