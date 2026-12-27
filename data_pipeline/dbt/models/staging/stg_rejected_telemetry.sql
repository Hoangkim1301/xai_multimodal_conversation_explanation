-- Rejected rows stay visible. Nothing is dropped silently.
select *, 'negative_rotation' as reject_reason
from {{ source('raw', 'telemetry') }}
where rotate < 0 or rotate is null
