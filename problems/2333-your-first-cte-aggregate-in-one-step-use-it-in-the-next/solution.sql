-- Customers whose orders add up to at least 500
WITH totals AS ( select customer_id, sum(amount) as total_spent
                from orders
                group by customer_id)
select c.customer_id, c.name, t.total_spent
from Customers c
join totals t
on c.customer_id = t.customer_id
where t.total_spent >= 500
