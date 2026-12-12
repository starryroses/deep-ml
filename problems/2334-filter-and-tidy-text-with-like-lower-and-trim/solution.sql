-- Gmail signups with a tidied address
SELECT signup_id, lower(trim(email))
FROM signups
where lower(trim(email)) like '%@gmail.com'