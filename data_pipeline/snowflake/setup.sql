-- Run once as ACCOUNTADMIN. NOT TESTED against a real account.
create warehouse if not exists factory_wh warehouse_size = 'XSMALL'
    auto_suspend = 60 auto_resume = true initially_suspended = true;
create database if not exists factory;
create schema if not exists factory.raw;
create schema if not exists factory.analytics;

create role if not exists factory_transformer;   -- dbt
create role if not exists factory_reader;        -- BI tools and citizen developers
grant usage on warehouse factory_wh to role factory_transformer;
grant usage on warehouse factory_wh to role factory_reader;
grant usage on database factory to role factory_transformer;
grant usage on database factory to role factory_reader;
grant usage on schema factory.raw to role factory_transformer;
grant select on all tables in schema factory.raw to role factory_transformer;
grant select on future tables in schema factory.raw to role factory_transformer;
grant create schema on database factory to role factory_transformer;
grant all on schema factory.analytics to role factory_transformer;
-- After the first dbt run, grant the reader role on the marts schema only:
-- grant usage on schema factory.analytics_marts to role factory_reader;
-- grant select on all tables in schema factory.analytics_marts to role factory_reader;

create stage if not exists factory.raw.lake file_format = (type = parquet);
