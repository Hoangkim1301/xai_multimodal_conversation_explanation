-- Every deduplicated staging row must reach the fact table (also after incremental runs).
select s.machine_id, s.event_time
from {{ ref('stg_telemetry') }} s
left join {{ ref('fact_telemetry') }} f
    on f.machine_id = s.machine_id and f.event_time = s.event_time
where f.machine_id is null
