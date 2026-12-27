select machine_id, event_time
from {{ ref('fact_telemetry') }}
group by machine_id, event_time
having count(*) > 1
