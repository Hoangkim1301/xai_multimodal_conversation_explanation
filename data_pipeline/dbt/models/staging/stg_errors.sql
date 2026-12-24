-- Deduplicated errors events.
with ranked as (
    select
        *,
        row_number() over (
            partition by machine_id, event_time, error_id
            order by ingested_at desc, id desc
        ) as rn
    from {{ source('raw', 'errors') }}
)
select machine_id, event_time, error_id, ingested_at
from ranked
where rn = 1
