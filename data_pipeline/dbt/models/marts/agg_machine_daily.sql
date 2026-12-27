-- Grain: one row per machine and day. The easy table for dashboards and citizen developers.
with sensors as (
    select
        machine_id,
        date_day,
        -- The machine version at the last reading of the day, so history keeps its old line.
        max_by(machine_key, event_time) as machine_key,
        avg(volt) as avg_volt,
        avg(rotate) as avg_rotate,
        avg(pressure) as avg_pressure,
        avg(vibration) as avg_vibration,
        count(*) as readings
    from {{ ref('fact_telemetry') }}
    group by machine_id, date_day
),
errors as (
    select machine_id, date_day, count(*) as error_count
    from {{ ref('fact_error') }} group by machine_id, date_day
),
maintenance as (
    select machine_id, date_day, count(*) as maintenance_count
    from {{ ref('fact_maintenance') }} group by machine_id, date_day
),
failures as (
    select machine_id, date_day, count(*) as failure_count
    from {{ ref('fact_failure') }} group by machine_id, date_day
)
select
    s.*,
    m.model,
    m.production_line,
    coalesce(e.error_count, 0) as error_count,
    coalesce(mt.maintenance_count, 0) as maintenance_count,
    coalesce(f.failure_count, 0) as failure_count
from sensors s
join {{ ref('dim_machine') }} m on m.machine_key = s.machine_key
left join errors e on e.machine_id = s.machine_id and e.date_day = s.date_day
left join maintenance mt on mt.machine_id = s.machine_id and mt.date_day = s.date_day
left join failures f on f.machine_id = s.machine_id and f.date_day = s.date_day
