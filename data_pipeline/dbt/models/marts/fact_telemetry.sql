-- Grain: one row per machine and hour.
{{ config(
    materialized='incremental',
    incremental_strategy='delete+insert',
    unique_key=['machine_id', 'event_time']
) }}

with new_rows as (
    select * from {{ ref('stg_telemetry') }}
    {% if is_incremental() %}
    -- Look back two days by ARRIVAL time, so late data and reruns are handled.
    where ingested_at >= (
        select {{ dbt.dateadd('day', -2, 'max(ingested_at)') }} from {{ this }}
    )
    {% endif %}
)
select
    n.machine_id,
    d.machine_key,
    cast(n.event_time as date) as date_day,
    n.event_time,
    n.volt,
    n.rotate,
    n.pressure,
    n.vibration,
    n.ingested_at
from new_rows n
join {{ ref('dim_machine') }} d
    on d.machine_id = n.machine_id
    and n.event_time >= d.valid_from
    and (d.valid_to is null or n.event_time < d.valid_to)
