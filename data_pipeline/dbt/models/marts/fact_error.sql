-- Grain: one row per machine, hour and error_id.
select
    s.machine_id,
    d.machine_key,
    cast(s.event_time as date) as date_day,
    s.event_time,
    s.error_id
from {{ ref('stg_errors') }} s
join {{ ref('dim_machine') }} d
    on d.machine_id = s.machine_id
    and s.event_time >= d.valid_from
    and (d.valid_to is null or s.event_time < d.valid_to)
