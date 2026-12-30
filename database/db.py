
import sqlite3
import json

from pathlib import Path
from datetime import datetime


# Project directory
BASE_DIR = Path(__file__).resolve().parents[1]

# Database location
DATABASE_PATH = BASE_DIR / "database" / "reviews.db"


# --------------------------------
# CREATE DATABASE AND TABLE
# --------------------------------

def create_table():

    connection = sqlite3.connect(DATABASE_PATH)

    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS reviews (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            review TEXT NOT NULL,

            sentiment TEXT NOT NULL,

            aspect_analysis TEXT,

            created_at TEXT NOT NULL,

            severity TEXT,

            spam TEXT,

            topics TEXT,

            customer_reply TEXT,

            ticket TEXT

        )
    """)

    # Check existing columns
    cursor.execute("PRAGMA table_info(reviews)")

    columns = [row[1] for row in cursor.fetchall()]

    # Add new columns if they do not exist
    new_columns = {

        "severity": "TEXT",

        "spam": "TEXT",

        "topics": "TEXT",

        "customer_reply": "TEXT",

        "ticket": "TEXT"

    }

    for column, data_type in new_columns.items():

        if column not in columns:

            cursor.execute(
                f"ALTER TABLE reviews ADD COLUMN {column} {data_type}"
            )

    connection.commit()

    connection.close()


# --------------------------------
# INSERT CUSTOMER REVIEW
# --------------------------------

def insert_review(
    review,
    sentiment,
    aspects,
    severity,
    spam,
    topics,
    customer_reply,
    ticket
):

    connection = sqlite3.connect(DATABASE_PATH)

    cursor = connection.cursor()

    created_at = datetime.now().isoformat(
        timespec="seconds"
    )

    cursor.execute("""
        INSERT INTO reviews (

            review,

            sentiment,

            aspect_analysis,

            created_at,

            severity,

            spam,

            topics,

            customer_reply,

            ticket

        )

        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)

    """, (

        review,

        str(sentiment),

        json.dumps(aspects),

        created_at,

        str(severity),

        str(spam),

        json.dumps(topics),

        str(customer_reply),

        json.dumps(ticket) if ticket else None

    ))

    connection.commit()

    connection.close()


# --------------------------------
# GET ALL CUSTOMER REVIEWS
# --------------------------------

def get_all_reviews():

    connection = sqlite3.connect(DATABASE_PATH)

    cursor = connection.cursor()

    cursor.execute("""
        SELECT *
        FROM reviews
        ORDER BY id DESC
    """)

    records = cursor.fetchall()

    connection.close()

    return records


# --------------------------------
# GET TOTAL REVIEW COUNT
# --------------------------------

def get_review_count():

    connection = sqlite3.connect(DATABASE_PATH)

    cursor = connection.cursor()

    cursor.execute("SELECT COUNT(*) FROM reviews")

    count = cursor.fetchone()[0]

    connection.close()

    return count


# --------------------------------
# RUN DATABASE FILE DIRECTLY
# --------------------------------

if __name__ == "__main__":

    create_table()

    print("Database created successfully!")

    print("Database location:", DATABASE_PATH)

    print("Total reviews:", get_review_count())
