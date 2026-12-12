SELECT
    o.order_id,
    SUM(oi.quantity) AS units,
    SUM(oi.quantity * p.price) AS items_total,
    SUM(oi.quantity * p.price) + o.shipping_fee AS order_total
FROM orders o
JOIN order_items oi
    ON o.order_id = oi.order_id
JOIN products p
    ON oi.product_id = p.product_id
GROUP BY
    o.order_id,
    o.shipping_fee;