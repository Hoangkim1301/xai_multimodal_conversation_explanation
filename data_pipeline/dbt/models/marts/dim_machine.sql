-- Grain: one row per machine version (SCD2).
with versions as (
    select
        *,
        row_number() over (partition by machine_id order by dbt_valid_from) as version_number
    from {{ ref('snap_machines') }}
)
select
    dbt_scd_id as machine_key,
    machine_id,
    model,
    age_years,
    production_line,
    version_number,
    -- The first version also covers events older than the first snapshot.
    case when version_number = 1 then cast('1900-01-01' as timestamp) else dbt_valid_from end
        as valid_from,
    dbt_valid_to as valid_to,
    dbt_valid_to is null as is_current
from versions
