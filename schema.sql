create extension if not exists pgcrypto;

create table if not exists public.telemetry_readings (
    timestamp timestamptz primary key,
    device text not null default 'esp32-dht22-01',
    status boolean,
    temperature double precision,
    humidity double precision,
    dew_point_c double precision,
    heat_index_c double precision,
    source text not null default 'firebase',
    created_at timestamptz not null default timezone('utc', now())
);

create table if not exists public.forecast_runs (
    id uuid primary key default gen_random_uuid(),
    created_at timestamptz not null default timezone('utc', now()),
    model_name text not null,
    window_name text not null,
    horizon_hours integer not null check (horizon_hours between 1 and 6),
    interval_seconds integer not null,
    history_points integer not null,
    rmse_temperature double precision,
    mae_temperature double precision,
    rmse_humidity double precision,
    mae_humidity double precision,
    advisory text
);

create table if not exists public.forecast_points (
    id uuid primary key default gen_random_uuid(),
    run_id uuid not null references public.forecast_runs(id) on delete cascade,
    target_timestamp timestamptz not null,
    target_name text not null check (target_name in ('temperature', 'humidity')),
    predicted_value double precision not null,
    lower_bound double precision not null,
    upper_bound double precision not null,
    created_at timestamptz not null default timezone('utc', now()),
    unique (run_id, target_timestamp, target_name)
);

create table if not exists public.accuracy_benchmarks (
    id uuid primary key default gen_random_uuid(),
    created_at timestamptz not null default timezone('utc', now()),
    model_name text not null,
    window_name text not null,
    horizon_hours integer not null check (horizon_hours between 1 and 6),
    rmse_temperature double precision,
    mae_temperature double precision,
    rmse_humidity double precision,
    mae_humidity double precision
);

create table if not exists public.alert_logs (
    id uuid primary key default gen_random_uuid(),
    created_at timestamptz not null default timezone('utc', now()),
    language text not null check (language in ('English', 'Hinglish')),
    severity text not null default 'info',
    message text not null,
    temperature_threshold double precision,
    humidity_threshold double precision
);

create index if not exists telemetry_readings_timestamp_idx
    on public.telemetry_readings (timestamp desc);
create index if not exists forecast_runs_created_at_idx
    on public.forecast_runs (created_at desc);
create index if not exists forecast_points_run_idx
    on public.forecast_points (run_id);
create index if not exists alert_logs_created_at_idx
    on public.alert_logs (created_at desc);
