SELECT
    CAST(DATE_TRUNC('month', opened_date) AS DATE) AS month,
    COUNT(*) AS tickets_opened,
    ROUND(AVG(DATE_DIFF('day', opened_date, closed_date)), 2) AS avg_days_to_close
FROM tickets
GROUP BY DATE_TRUNC('month', opened_date)
ORDER BY month;