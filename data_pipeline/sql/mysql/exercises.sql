-- SQL practice on the source database. Write each query yourself before looking anything up.
-- Run: docker compose exec mysql mysql -ufactory -pfactory-local factory

-- 1. How many telemetry rows does each machine have? Show the 5 machines with the most rows.

-- 2. Which (machine_id, event_time) pairs occur more than once in telemetry?

-- 3. With a CTE and ROW_NUMBER(), keep only the latest arrival of each reading.

-- 4. Average vibration per machine per day.

-- 5. For each machine, a 24 hour rolling average of vibration (window frame), after removing duplicates.

-- 6. For each failure, how many errors did that machine have in the 24 hours before it?

-- 7. Which failures have no maintenance row for the same machine, time and component?

-- 8. Time between two maintenance events of the same component, per machine (LAG).

-- 9. The top 2 machines by number of failures within each model (DENSE_RANK).

-- 10. Read the error code and shift from machine_logs.payload and count errors per shift.

-- 11. Run EXPLAIN on a query for one machine and one day. Which index is used? What changes
--     if you wrap event_time in DATE()?

-- 12. Upsert: change the age of a machine with INSERT ... ON DUPLICATE KEY UPDATE.
