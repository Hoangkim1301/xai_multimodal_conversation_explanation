-- Current state of each machine: the newest full snapshot in the lake.
with ranked as (
    select
        *,
        row_number() over (partition by machine_id order by load_date desc) as rn
    from {{ source('raw', 'machines') }}
)
select machine_id, model, age_years, production_line, updated_at
from ranked
where rn = 1
