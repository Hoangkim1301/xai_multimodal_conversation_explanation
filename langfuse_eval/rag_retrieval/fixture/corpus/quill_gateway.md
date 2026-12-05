<!-- page 1 -->

# Quill Gateway Notes

FIXTURE: synthetic text for the retrieval harness. It describes an invented product.

## 1 Routing

The Quill gateway forwards Zephyr T3 readings to the cloud every 60 seconds over MQTT.

<!-- page 2 -->

## 2 Retention

Quill keeps readings for 30 days. Older readings are deleted automatically at midnight.
