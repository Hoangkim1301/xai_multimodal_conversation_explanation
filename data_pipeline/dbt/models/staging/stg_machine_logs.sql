-- Semi-structured source: parse the JSON document into columns.
with parsed as (
    select distinct
        cast({{ json_text('payload', 'machine_id') }} as integer) as machine_id,
        cast({{ json_text('payload', 'ts') }} as timestamp) as event_time,
        {{ json_text('payload', 'level') }} as log_level,
        {{ json_text('payload', 'error.code') }} as error_code,
        {{ json_text('payload', 'shift') }} as shift_name
    from {{ source('raw', 'machine_logs') }}
)
select * from parsed
