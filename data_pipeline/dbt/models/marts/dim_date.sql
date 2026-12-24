-- Grain: one row per calendar day that has data.
with days as (
    select date_day from {{ ref('fact_telemetry') }}
    union
    select date_day from {{ ref('fact_maintenance') }}
)
select
    date_day,
    extract(year from date_day) as year_number,
    extract(month from date_day) as month_number,
    extract(quarter from date_day) as quarter_number,
    extract(dayofweek from date_day) as day_of_week
from days
