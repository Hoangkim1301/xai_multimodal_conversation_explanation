-- Operational (OLTP) source. Event tables are append-only and have no unique key on the
-- business columns on purpose: real devices resend data, and the warehouse must deduplicate.

CREATE TABLE IF NOT EXISTS machines (
    machine_id      INT PRIMARY KEY,
    model           VARCHAR(20) NOT NULL,
    age_years       INT NOT NULL,
    production_line VARCHAR(10) NOT NULL,       -- simulated attribute
    updated_at      DATETIME NOT NULL
);

CREATE TABLE IF NOT EXISTS telemetry (
    id          BIGINT AUTO_INCREMENT PRIMARY KEY,
    machine_id  INT NOT NULL,
    event_time  DATETIME NOT NULL,
    volt        DOUBLE,
    rotate      DOUBLE,
    pressure    DOUBLE,
    vibration   DOUBLE,
    ingested_at DATETIME NOT NULL,              -- simulated arrival time
    KEY ix_telemetry_ingested (ingested_at),
    KEY ix_telemetry_machine_time (machine_id, event_time),
    FOREIGN KEY (machine_id) REFERENCES machines (machine_id)
);

CREATE TABLE IF NOT EXISTS errors (
    id          BIGINT AUTO_INCREMENT PRIMARY KEY,
    machine_id  INT NOT NULL,
    event_time  DATETIME NOT NULL,
    error_id    VARCHAR(20) NOT NULL,
    ingested_at DATETIME NOT NULL,
    KEY ix_errors_ingested (ingested_at),
    FOREIGN KEY (machine_id) REFERENCES machines (machine_id)
);

CREATE TABLE IF NOT EXISTS maintenance (
    id          BIGINT AUTO_INCREMENT PRIMARY KEY,
    machine_id  INT NOT NULL,
    event_time  DATETIME NOT NULL,
    component   VARCHAR(20) NOT NULL,
    ingested_at DATETIME NOT NULL,
    KEY ix_maintenance_ingested (ingested_at),
    FOREIGN KEY (machine_id) REFERENCES machines (machine_id)
);

CREATE TABLE IF NOT EXISTS failures (
    id          BIGINT AUTO_INCREMENT PRIMARY KEY,
    machine_id  INT NOT NULL,
    event_time  DATETIME NOT NULL,
    component   VARCHAR(20) NOT NULL,
    ingested_at DATETIME NOT NULL,
    KEY ix_failures_ingested (ingested_at),
    FOREIGN KEY (machine_id) REFERENCES machines (machine_id)
);

-- Semi-structured source: one JSON document per machine log line.
CREATE TABLE IF NOT EXISTS machine_logs (
    id          BIGINT AUTO_INCREMENT PRIMARY KEY,
    payload     JSON NOT NULL,
    ingested_at DATETIME NOT NULL,
    KEY ix_logs_ingested (ingested_at)
);

-- How far the simulator has replayed, so running it twice inserts nothing twice.
CREATE TABLE IF NOT EXISTS replay_state (
    id             TINYINT PRIMARY KEY,
    replayed_until DATETIME NOT NULL
);
