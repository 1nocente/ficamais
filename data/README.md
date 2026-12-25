# Dados

Coloque os CSVs da **Brazilian E-Commerce Public Dataset by Olist** em `data/raw/`.

Arquivos esperados:

- `olist_orders_dataset.csv`
- `olist_customers_dataset.csv`
- `olist_order_items_dataset.csv`
- `olist_order_payments_dataset.csv`
- `olist_order_reviews_dataset.csv`
- `olist_products_dataset.csv`
- `olist_sellers_dataset.csv`
- `olist_geolocation_dataset.csv`
- `product_category_name_translation.csv`

A base é publicada no Kaggle sob **CC BY-NC-SA 4.0**. Este repositório não redistribui os CSVs brutos. Uso planejado: portfólio não comercial, com atribuição à Olist.

Depois de baixar, rode:

```bash
python scripts/preparar_dados.py
```
