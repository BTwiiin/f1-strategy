-- Reference tables: circuits from the meeting schedule; event rules and tyre nominations
-- are filled from config/reference/events.csv by canonical._create_references.

CREATE TABLE ref_circuit AS
SELECT DISTINCT circuit_key, circuit_short_name, location, country_name
FROM src_meetings WHERE circuit_key IS NOT NULL ORDER BY circuit_key;

CREATE TABLE ref_event_rules (season BIGINT, meeting_key BIGINT, meeting_name VARCHAR,
    race_laps BIGINT, min_distinct_dry_compounds BIGINT, min_pit_stops BIGINT,
    max_stint_laps BIGINT, max_set_age_laps BIGINT, event_rules VARCHAR, source VARCHAR);

CREATE TABLE ref_tyre_nomination (season BIGINT, meeting_key BIGINT, compound VARCHAR,
    compound_code VARCHAR, source VARCHAR);
