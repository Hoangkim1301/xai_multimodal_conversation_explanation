-- Deduplicated maintenance events.
with ranked as (
    select
        *,
        row_number() over (
            partition by machine_id, event_time, component
            order by ingested_at desc, id desc
        ) as rn
    from {{ source('raw', 'maintenance') }}
)
select machine_id, event_time, component, ingested_at
from ranked
where rn = 1
