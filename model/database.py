import psycopg2 as pg
import os
import dotenv

dotenv.load_dotenv()

def connect_to_database():
    DB_USER = os.getenv("POSTGRES_USER")
    DB_PASSWORD = os.getenv("POSTGRES_PASSWORD")
    DB_NAME = os.getenv("POSTGRES_DB")

    try:
        conn = pg.connect(
            host="db",
            user=DB_USER,
            password=DB_PASSWORD,
            database=DB_NAME,
            port=5432
        )
        print("Connected successfully")
        return conn
    
    except Exception as e:
        print(f"Error connecting to database: {e}")
        return None
    

def check_if_table_exists():
    conn = connect_to_database()
    if not conn:
        return False
    
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT EXISTS (SELECT 1 FROM information_schema.tables WHERE table_name = 'emails')")
        exists = cursor.fetchone()[0]

        if not exists:
            cursor.execute("CREATE TABLE emails (id SERIAL PRIMARY KEY, email VARCHAR(255) NOT NULL)")
            conn.commit()
            print("Table created")
        else:
            print("Table exists")

        return exists
    except Exception as e:
        print(f"Error: {e}")
        return False
    finally:
        cursor.close()
        conn.close()

def get_emails():
    conn = connect_to_database()
    cursor = conn.cursor()

    try:
        cursor.execute("SELECT email FROM emails")
        return [row[0] for row in cursor.fetchall()]
    finally:
        cursor.close()
        conn.close()