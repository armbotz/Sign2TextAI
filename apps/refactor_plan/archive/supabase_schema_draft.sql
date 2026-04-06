-- Draft schema for Sign2TextAI platform
-- Intended for review before production use.

create extension if not exists pgcrypto;

-- ------------------------------------------------------------------
-- profiles
-- ------------------------------------------------------------------
create table if not exists public.profiles (
  id uuid primary key references auth.users(id) on delete cascade,
  display_name text,
  avatar_url text,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

alter table public.profiles enable row level security;

create policy "profiles_select_own"
on public.profiles
for select
using (auth.uid() = id);

create policy "profiles_insert_own"
on public.profiles
for insert
with check (auth.uid() = id);

create policy "profiles_update_own"
on public.profiles
for update
using (auth.uid() = id)
with check (auth.uid() = id);

create or replace function public.handle_new_user()
returns trigger
language plpgsql
security definer
set search_path = ''
as $$
begin
  insert into public.profiles (id, display_name, avatar_url)
  values (
    new.id,
    coalesce(new.raw_user_meta_data ->> 'name', ''),
    coalesce(new.raw_user_meta_data ->> 'avatar_url', '')
  )
  on conflict (id) do nothing;
  return new;
end;
$$;

drop trigger if exists on_auth_user_created on auth.users;
create trigger on_auth_user_created
after insert on auth.users
for each row execute procedure public.handle_new_user();

-- ------------------------------------------------------------------
-- translation_sessions
-- ------------------------------------------------------------------
create table if not exists public.translation_sessions (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references auth.users(id) on delete cascade,
  client_type text not null check (client_type in ('mobile', 'web')),
  mode text not null check (mode in ('asl', 'voice')),
  status text not null default 'created' check (status in ('created','running','paused','stopped','failed','saved')),
  started_at timestamptz not null default now(),
  ended_at timestamptz,
  metadata jsonb not null default '{}'::jsonb,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create index if not exists idx_translation_sessions_user_id on public.translation_sessions(user_id);
create index if not exists idx_translation_sessions_started_at on public.translation_sessions(started_at desc);

alter table public.translation_sessions enable row level security;

create policy "translation_sessions_select_own"
on public.translation_sessions
for select
using (auth.uid() = user_id);

create policy "translation_sessions_insert_own"
on public.translation_sessions
for insert
with check (auth.uid() = user_id);

create policy "translation_sessions_update_own"
on public.translation_sessions
for update
using (auth.uid() = user_id)
with check (auth.uid() = user_id);

create policy "translation_sessions_delete_own"
on public.translation_sessions
for delete
using (auth.uid() = user_id);

-- ------------------------------------------------------------------
-- session_events
-- ------------------------------------------------------------------
create table if not exists public.session_events (
  id bigint generated always as identity primary key,
  session_id uuid not null references public.translation_sessions(id) on delete cascade,
  seq integer not null,
  event_type text not null,
  content text,
  confidence real,
  metadata jsonb not null default '{}'::jsonb,
  created_at timestamptz not null default now(),
  unique (session_id, seq)
);

create index if not exists idx_session_events_session_id on public.session_events(session_id);
create index if not exists idx_session_events_created_at on public.session_events(created_at desc);

alter table public.session_events enable row level security;

create policy "session_events_select_own"
on public.session_events
for select
using (
  exists (
    select 1
    from public.translation_sessions s
    where s.id = session_events.session_id
      and s.user_id = auth.uid()
  )
);

create policy "session_events_insert_own"
on public.session_events
for insert
with check (
  exists (
    select 1
    from public.translation_sessions s
    where s.id = session_events.session_id
      and s.user_id = auth.uid()
  )
);

create policy "session_events_update_own"
on public.session_events
for update
using (
  exists (
    select 1
    from public.translation_sessions s
    where s.id = session_events.session_id
      and s.user_id = auth.uid()
  )
)
with check (
  exists (
    select 1
    from public.translation_sessions s
    where s.id = session_events.session_id
      and s.user_id = auth.uid()
  )
);

create policy "session_events_delete_own"
on public.session_events
for delete
using (
  exists (
    select 1
    from public.translation_sessions s
    where s.id = session_events.session_id
      and s.user_id = auth.uid()
  )
);

-- ------------------------------------------------------------------
-- saved_transcripts
-- ------------------------------------------------------------------
create table if not exists public.saved_transcripts (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references auth.users(id) on delete cascade,
  session_id uuid references public.translation_sessions(id) on delete set null,
  title text,
  body text not null,
  metadata jsonb not null default '{}'::jsonb,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create index if not exists idx_saved_transcripts_user_id on public.saved_transcripts(user_id);
create index if not exists idx_saved_transcripts_created_at on public.saved_transcripts(created_at desc);

alter table public.saved_transcripts enable row level security;

create policy "saved_transcripts_select_own"
on public.saved_transcripts
for select
using (auth.uid() = user_id);

create policy "saved_transcripts_insert_own"
on public.saved_transcripts
for insert
with check (auth.uid() = user_id);

create policy "saved_transcripts_update_own"
on public.saved_transcripts
for update
using (auth.uid() = user_id)
with check (auth.uid() = user_id);

create policy "saved_transcripts_delete_own"
on public.saved_transcripts
for delete
using (auth.uid() = user_id);

