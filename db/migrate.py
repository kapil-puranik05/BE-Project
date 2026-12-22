"""Create the PostgreSQL and Neo4j schemas. Safe to run more than once.

Run:  python -m db.migrate
Settings come from the environment or .env (see .env.example).
"""

import os
import pathlib
import re

import psycopg
from neo4j import GraphDatabase

HERE = pathlib.Path(__file__).resolve().parent


def load_env(path=HERE.parent / ".env"):
    """Read simple NAME=value lines. Existing environment variables win."""
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            name, sep, value = line.partition("=")
            if sep and not name.strip().startswith("#"):
                os.environ.setdefault(name.strip(), value.strip())


def postgres_connection():
    return psycopg.connect(
        host=os.environ.get("POSTGRES_HOST", "127.0.0.1"),
        port=os.environ.get("POSTGRES_PORT", "5433"),
        dbname=os.environ.get("POSTGRES_DB", "fedlineage"),
        user=os.environ.get("POSTGRES_USER", "fedlineage"),
        password=os.environ["POSTGRES_PASSWORD"],
        connect_timeout=10,
    )


def neo4j_driver():
    return GraphDatabase.driver(
        os.environ.get("NEO4J_URI", "bolt://127.0.0.1:7687"),
        auth=("neo4j", os.environ["NEO4J_PASSWORD"]),
    )


def cypher_statements(text):
    text = re.sub(r"^\s*//.*$", "", text, flags=re.MULTILINE)
    return [s.strip() for s in text.split(";") if s.strip()]


def migrate_postgres(conn):
    for path in sorted((HERE / "postgres").glob("*.sql")):
        conn.execute(path.read_text(encoding="utf-8"))
    conn.commit()


def migrate_neo4j(driver):
    for path in sorted((HERE / "neo4j").glob("*.cypher")):
        for statement in cypher_statements(path.read_text(encoding="utf-8")):
            driver.execute_query(statement)


def main():
    load_env()
    with postgres_connection() as conn:
        migrate_postgres(conn)
    print("PostgreSQL schema ready")
    with neo4j_driver() as driver:
        migrate_neo4j(driver)
    print("Neo4j schema ready")


if __name__ == "__main__":
    main()
