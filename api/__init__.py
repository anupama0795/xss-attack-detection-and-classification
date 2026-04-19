from flask import Blueprint

bp = Blueprint("api", __name__)

from . import predict
from . import history
from . import info
