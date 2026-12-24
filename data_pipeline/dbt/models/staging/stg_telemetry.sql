-- One row per machine and hour: broken readings removed, the latest arrival wins.
with valid as (
    select * from {{ source('raw', 'telemetry') }}
    where rotate >= 0
),
ranked as (
    select
        *,
        row_number() over (
            partition by machine_id, event_time
            order by ingested_at desc, id desc
        ) as rn
    from valid
)
select machine_id, event_time, volt, rotate, pressure, vibration, ingested_at
from ranked
where rn = 1
