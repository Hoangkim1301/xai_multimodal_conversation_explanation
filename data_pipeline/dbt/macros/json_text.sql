{# Read one text value from a JSON string. `path` is dot separated, e.g. 'error.code'. #}
{% macro json_text(column, path) %}
  {{ return(adapter.dispatch('json_text', 'factory')(column, path)) }}
{% endmacro %}

{% macro default__json_text(column, path) %}
  json_extract_string({{ column }}, '$.{{ path }}')
{% endmacro %}

{% macro snowflake__json_text(column, path) %}
  get_path(parse_json({{ column }}), '{{ path }}')::string
{% endmacro %}
