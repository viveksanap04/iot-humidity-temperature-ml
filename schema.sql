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

alter table public.telemetry_readings enable row level security;
alter table public.forecast_runs enable row level security;
alter table public.forecast_points enable row level security;
alter table public.accuracy_benchmarks enable row level security;
alter table public.alert_logs enable row level security;

create policy "Public can read telemetry"
    on public.telemetry_readings for select
    to anon, authenticated
    using (true);

create policy "Public can read forecasts"
    on public.forecast_runs for select
    to anon, authenticated
    using (true);

create policy "Public can read forecast points"
    on public.forecast_points for select
    to anon, authenticated
    using (true);

create policy "Server can insert telemetry"
    on public.telemetry_readings for insert
    to service_role
    with check (true);

create policy "Server can update telemetry"
    on public.telemetry_readings for update
    to service_role
    using (true)
    with check (true);

create policy "Server can insert forecast runs"
    on public.forecast_runs for insert
    to service_role
    with check (true);

create policy "Server can insert forecast points"
    on public.forecast_points for insert
    to service_role
    with check (true);

create or replace function public.insert_forecast_run(
    p_forecast_run jsonb,
    p_points jsonb default '[]'::jsonb
) returns uuid
language plpgsql
security invoker
as $$
declare
    v_run_id uuid;
begin
    insert into public.forecast_runs (
        model_name,
        window_name,
        horizon_hours,
        interval_seconds,
        history_points,
        rmse_temperature,
        mae_temperature,
        rmse_humidity,
        mae_humidity,
        advisory
    )
    values (
        p_forecast_run->>'model_name',
        p_forecast_run->>'window_name',
        (p_forecast_run->>'horizon_hours')::integer,
        (p_forecast_run->>'interval_seconds')::integer,
        (p_forecast_run->>'history_points')::integer,
        (p_forecast_run->>'rmse_temperature')::double precision,
        (p_forecast_run->>'mae_temperature')::double precision,
        (p_forecast_run->>'rmse_humidity')::double precision,
        (p_forecast_run->>'mae_humidity')::double precision,
        p_forecast_run->>'advisory'
    )
    returning id into v_run_id;

    insert into public.forecast_points (
        run_id,
        target_timestamp,
        target_name,
        predicted_value,
        lower_bound,
        upper_bound
    )
    select
        v_run_id,
        (point->>'target_timestamp')::timestamptz,
        point->>'target_name',
        (point->>'predicted_value')::double precision,
        (point->>'lower_bound')::double precision,
        (point->>'upper_bound')::double precision
    from jsonb_array_elements(coalesce(p_points, '[]'::jsonb)) as point;

    return v_run_id;
end;
$$;

revoke all on function public.insert_forecast_run(jsonb, jsonb) from public;
revoke all on function public.insert_forecast_run(jsonb, jsonb) from anon;
grant execute on function public.insert_forecast_run(jsonb, jsonb) to service_role;
