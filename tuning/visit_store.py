"""PostgreSQL storage for Davi visit distributions (tb_visit_runs, tb_visit_decisions).

Schema: santoriniMediator/database/postgres/migrations/2026-12-07_visit_distributions.sql.
A decision is keyed by its turn in tb_match_moves (match_id, ply), so a match's accepted turns
are written there first (ON CONFLICT DO NOTHING; ply one-based, side TRUE = gray).
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass

import psycopg2
from dotenv import dotenv_values

from davi_visits import MEDIATOR, Decision, SearchOutput

sys.path.insert(0, str(MEDIATOR))


def connect():
    url = dotenv_values(MEDIATOR / ".env")["DATABASE_URL"]
    return psycopg2.connect(url.replace("postgresql+psycopg2://", "postgresql://"))


@dataclass
class Match:
    match_id: int
    position: str
    moves: list[str]


def start_position(cur, match_id):
    from database.postgres.postgres_interface import reconstruct_position_str

    cur.execute("""
        SELECT m.full_starting_pos, m.starting_pos::text, gg.god_name, gb.god_name
        FROM tb_matches m
        JOIN tb_match_participants pg ON pg.match_id = m.match_id AND pg.side
        JOIN tb_match_participants pb ON pb.match_id = m.match_id AND NOT pb.side
        JOIN tb_gods gg ON gg.god_id = pg.god_id
        JOIN tb_gods gb ON gb.god_id = pb.god_id
        WHERE m.match_id = %s""", (match_id,))
    full, bits, gray_god, blue_god = cur.fetchone()
    return full or reconstruct_position_str(bits, gray_god, blue_god)


def load_matches(conn, where, params=()):
    """Matches with a lossless replay (moves_text) selected by a WHERE clause on tb_matches m."""
    with conn.cursor() as cur:
        cur.execute(f"SELECT m.match_id, m.moves_text FROM tb_matches m WHERE m.moves_text <> '' AND {where} "
                    "ORDER BY m.match_id", params)
        rows = cur.fetchall()
        return [Match(mid, start_position(cur, mid), text.split()) for mid, text in rows]


def ensure_run(conn, name, purpose, engine_name, build, settings, notes=None):
    with conn.cursor() as cur:
        cur.execute("SELECT run_id, settings FROM tb_visit_runs WHERE name = %s", (name,))
        row = cur.fetchone()
        if row:
            if row[1] != settings:
                raise ValueError(f"run {name} exists with other settings: {row[1]}")
            return row[0]
        cur.execute("SELECT engine_id FROM tb_engines WHERE engine_name = %s", (engine_name,))
        engine = cur.fetchone()
        if not engine:
            raise ValueError(f"engine {engine_name} is not registered")
        cur.execute("""INSERT INTO tb_visit_runs (name, purpose, engine_id, build, settings, notes)
                       VALUES (%s, %s, %s, %s, %s, %s) RETURNING run_id""",
                    (name, purpose, engine[0], build, json.dumps(settings), notes))
        run_id = cur.fetchone()[0]
    conn.commit()
    return run_id


def ensure_turns(cur, match: Match):
    gray_starts = match.position[50] == "0"
    cur.executemany("""INSERT INTO tb_match_moves (match_id, ply, side, move_text) VALUES (%s, %s, %s, %s)
                       ON CONFLICT (match_id, ply) DO NOTHING""",
                    [(match.match_id, ply, gray_starts == bool(ply % 2), text)
                     for ply, text in enumerate(match.moves, start=1)])


def insert_decision(cur, run_id, match_id, ply, position, prefix, budget, played,
                    out: SearchOutput, seconds=None, corpus_decision=None, corpus_segment=None, corpus_game=None):
    """Stores the root decision of a search (out.decisions[0]).

    played is stored only when it is among the stored children: a win-check answer lists just the
    winning action it found, and the game may have played another one (it stays in tb_match_moves)."""
    d: Decision = out.decisions[0]
    wincheck = d.source == "wincheck"
    if played is not None and played not in {c.action for c in d.children}:
        played = None
    cur.execute("""
        INSERT INTO tb_visit_decisions (run_id, match_id, ply, position, prefix, budget, phase, played,
            visits, inherited, evaluations, q, proven, proof_dist, best, win_check,
            actions, child_visits, child_q, child_prior, child_proven, child_proof_dist, seconds,
            corpus_decision, corpus_segment, corpus_game)
        VALUES (%s, %s, %s, %s, %s::smallint[], %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                %s::smallint[], %s, %s::real[], %s::real[], %s::smallint[], %s::smallint[], %s, %s, %s, %s)
        ON CONFLICT DO NOTHING""",
        (run_id, match_id, ply, position, list(prefix), budget, d.phase, played,
         d.visits, out.info.get("reused", 0), out.info.get("nodes", 0), d.q, d.proven, d.proof_dist,
         d.best, wincheck,
         [c.action for c in d.children], [c.visits for c in d.children], [c.q for c in d.children],
         None if wincheck else [c.prior for c in d.children],
         [c.proven for c in d.children], [c.proof_dist for c in d.children], seconds, corpus_decision,
         corpus_segment, corpus_game))
