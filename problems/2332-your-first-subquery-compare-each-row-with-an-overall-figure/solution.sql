-- Stores that sold more than the average store
SELECT store_id, city, weekly_sales
FROM stores
where weekly_sales > (SELECT avg(weekly_sales) from stores)
