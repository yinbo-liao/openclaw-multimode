#!/usr/bin/env python3
"""Initialize (or reset) the application database.

Creates all tables defined in storage/database.py.
Supports --drop for clean reinitialization and --seed for development data.

Usage:
    python scripts/init_db.py
    python scripts/init_db.py --drop
    python scripts/init_db.py --seed
    python scripts/init_db.py --drop --seed
"""

import argparse
import asyncio
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from storage.database import db_manager, Base
from config.settings import get_settings


async def drop_tables():
    """Drop all existing tables."""
    if db_manager.engine is None:
        await db_manager.initialize()

    async with db_manager.engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    print("✓ All tables dropped")


async def create_tables():
    """Create all tables."""
    await db_manager.initialize()
    print("✓ All tables created")


async def seed_data():
    """Insert sample data for development/testing."""
    print("Seeding database with sample data...")

    today = datetime.now()
    sample_sessions = ["session_dev_01", "session_dev_02"]

    for days_ago in range(7):
        date = (today - timedelta(days=days_ago)).strftime("%Y-%m-%d")

        for session_id in sample_sessions:
            await db_manager.add_conversation(
                date=date,
                role="user",
                content=f"Sample user message on {date} in {session_id}",
                session_id=session_id,
            )
            await db_manager.add_conversation(
                date=date,
                role="assistant",
                content=f"Sample assistant response on {date} in {session_id}",
                session_id=session_id,
            )

    # Add a summary for yesterday
    yesterday = (today - timedelta(days=1)).strftime("%Y-%m-%d")
    await db_manager.save_summary(
        date=yesterday,
        summary="Sample daily summary — development data only.",
        format_type="default",
        count=4,
        metadata={
            "key_topics": ["development", "testing"],
            "action_items": ["Verify database works"],
            "sentiment": "positive",
        },
    )

    print("✓ Sample data seeded (7 days, 2 sessions each)")


async def main():
    parser = argparse.ArgumentParser(description="Initialize the application database")
    parser.add_argument("--drop", action="store_true", help="Drop all tables before creating")
    parser.add_argument("--seed", action="store_true", help="Insert sample development data")
    args = parser.parse_args()

    settings = get_settings()
    print(f"Database: {settings.database_url}")
    print("-" * 50)

    try:
        if args.drop:
            print("Dropping tables...")
            await drop_tables()

        print("Creating tables...")
        await create_tables()

        if args.seed:
            await seed_data()

        # Show stats
        stats = await db_manager.get_stats()
        print("-" * 50)
        print("Database status:")
        for key, value in stats.items():
            print(f"  {key}: {value}")

        # Health check
        health = await db_manager.health_check()
        print(f"  Health: {health['status']} ({health.get('latency_ms', 'N/A')}ms)")

        print("-" * 50)
        print("✓ Database initialization complete")

    except Exception as e:
        print(f"✗ Error: {e}")
        sys.exit(1)
    finally:
        await db_manager.close()


if __name__ == "__main__":
    asyncio.run(main())
