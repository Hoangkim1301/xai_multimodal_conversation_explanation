{% set ordered = 'partition by t.machine_id order by t.event_time rows between ' %}
{% set last_3h = ordered ~ '2 preceding and current row' %}
{% set last_24h = ordered ~ '23 preceding and current row' %}
-- Grain: one row per machine every 3 hours. Features use only data up to `feature_time`;
-- the label looks strictly after it (next 24 hours). Keeping these apart prevents leakage.
with hourly_errors as (
    select
        machine_id,
        event_time,
        sum(case when error_id = 'error1' then 1 else 0 end) as error1,
        sum(case when error_id = 'error2' then 1 else 0 end) as error2,
        sum(case when error_id = 'error3' then 1 else 0 end) as error3,
        sum(case when error_id = 'error4' then 1 else 0 end) as error4,
        sum(case when error_id = 'error5' then 1 else 0 end) as error5
    from {{ ref('fact_error') }}
    group by machine_id, event_time
),
windows as (
    select
        t.machine_id,
        t.event_time,
        avg(t.volt) over ({{ last_3h }}) as volt_mean_3h,
        avg(t.volt) over ({{ last_24h }}) as volt_mean_24h,
        stddev_samp(t.volt) over ({{ last_24h }}) as volt_std_24h,
        avg(t.rotate) over ({{ last_3h }}) as rotate_mean_3h,
        avg(t.rotate) over ({{ last_24h }}) as rotate_mean_24h,
        stddev_samp(t.rotate) over ({{ last_24h }}) as rotate_std_24h,
        avg(t.pressure) over ({{ last_3h }}) as pressure_mean_3h,
        avg(t.pressure) over ({{ last_24h }}) as pressure_mean_24h,
        stddev_samp(t.pressure) over ({{ last_24h }}) as pressure_std_24h,
        avg(t.vibration) over ({{ last_3h }}) as vibration_mean_3h,
        avg(t.vibration) over ({{ last_24h }}) as vibration_mean_24h,
        stddev_samp(t.vibration) over ({{ last_24h }}) as vibration_std_24h,
        sum(coalesce(e.error1, 0)) over ({{ last_24h }}) as error1_count_24h,
        sum(coalesce(e.error2, 0)) over ({{ last_24h }}) as error2_count_24h,
        sum(coalesce(e.error3, 0)) over ({{ last_24h }}) as error3_count_24h,
        sum(coalesce(e.error4, 0)) over ({{ last_24h }}) as error4_count_24h,
        sum(coalesce(e.error5, 0)) over ({{ last_24h }}) as error5_count_24h,
        count(*) over ({{ last_24h }}) as hours_in_window
    from {{ ref('fact_telemetry') }} t
    left join hourly_errors e
        on e.machine_id = t.machine_id and e.event_time = t.event_time
),
grid as (
    select * from windows
    where extract(hour from event_time) % 3 = 0 and hours_in_window = 24
),
last_maintenance as (
    select
        g.machine_id,
        g.event_time,
        max(case when m.component = 'comp1' then m.event_time end) as comp1_at,
        max(case when m.component = 'comp2' then m.event_time end) as comp2_at,
        max(case when m.component = 'comp3' then m.event_time end) as comp3_at,
        max(case when m.component = 'comp4' then m.event_time end) as comp4_at
    from grid g
    left join {{ ref('fact_maintenance') }} m
        on m.machine_id = g.machine_id and m.event_time <= g.event_time
    group by g.machine_id, g.event_time
),
upcoming_failures as (
    select distinct g.machine_id, g.event_time
    from grid g
    join {{ ref('fact_failure') }} f
        on f.machine_id = g.machine_id
        and f.event_time > g.event_time
        and f.event_time <= {{ dbt.dateadd('hour', 24, 'g.event_time') }}
),
horizon as (
    select max(event_time) as last_event from {{ ref('fact_telemetry') }}
)
select
    g.machine_id,
    g.event_time as feature_time,
    d.model,
    d.age_years,
    g.volt_mean_3h,
    g.volt_mean_24h,
    g.volt_std_24h,
    g.rotate_mean_3h,
    g.rotate_mean_24h,
    g.rotate_std_24h,
    g.pressure_mean_3h,
    g.pressure_mean_24h,
    g.pressure_std_24h,
    g.vibration_mean_3h,
    g.vibration_mean_24h,
    g.vibration_std_24h,
    g.error1_count_24h,
    g.error2_count_24h,
    g.error3_count_24h,
    g.error4_count_24h,
    g.error5_count_24h,
    coalesce({{ dbt.datediff('lm.comp1_at', 'g.event_time', 'hour') }} / 24.0, 999)
        as days_since_comp1,
    coalesce({{ dbt.datediff('lm.comp2_at', 'g.event_time', 'hour') }} / 24.0, 999)
        as days_since_comp2,
    coalesce({{ dbt.datediff('lm.comp3_at', 'g.event_time', 'hour') }} / 24.0, 999)
        as days_since_comp3,
    coalesce({{ dbt.datediff('lm.comp4_at', 'g.event_time', 'hour') }} / 24.0, 999)
        as days_since_comp4,
    -- NULL when the next 24 hours are not fully known yet.
    case
        when {{ dbt.dateadd('hour', 24, 'g.event_time') }} > h.last_event then null
        when u.machine_id is not null then 1
        else 0
    end as failure_next_24h
from grid g
join {{ ref('dim_machine') }} d on d.machine_id = g.machine_id and d.is_current
join last_maintenance lm on lm.machine_id = g.machine_id and lm.event_time = g.event_time
left join upcoming_failures u on u.machine_id = g.machine_id and u.event_time = g.event_time
cross join horizon h
