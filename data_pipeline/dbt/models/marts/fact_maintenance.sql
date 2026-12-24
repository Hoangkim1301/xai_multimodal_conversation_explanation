-- Grain: one row per machine, hour and component.
select
    s.machine_id,
    d.machine_key,
    cast(s.event_time as date) as date_day,
    s.event_time,
    s.component
from {{ ref('stg_maintenance') }} s
join {{ ref('dim_machine') }} d
    on d.machine_id = s.machine_id
    and s.event_time >= d.valid_from
    and (d.valid_to is null or s.event_time < d.valid_to)
