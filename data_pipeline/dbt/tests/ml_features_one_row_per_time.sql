select machine_id, feature_time
from {{ ref('ml_features') }}
group by machine_id, feature_time
having count(*) > 1
