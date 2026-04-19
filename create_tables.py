# create_tables.py
from app import create_app
from core.database import db

app = create_app()
with app.app_context():
    print("Creating database tables...")
    db.create_all()
    print("DONE")
