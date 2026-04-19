from flask import Flask, render_template
from core.config import Config
from core.database import db
from api import bp as api_bp
import os


def create_app(config_class=Config):
    app = Flask(__name__)
    app.config.from_object(config_class)

    # Init DB
    db.init_app(app)

    # Register API Blueprint
    app.register_blueprint(api_bp, url_prefix="/api")

    # Index route
    @app.route("/")
    def index():
        return render_template("index.html")

    return app
