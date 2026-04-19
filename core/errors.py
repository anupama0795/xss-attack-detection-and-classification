from flask import jsonify, current_app

def register_error_handlers(app):

    @app.errorhandler(400)
    def bad_request(e):
        current_app.logger.warning(f"400 Bad Request: {e}")
        return jsonify({"error": "Bad Request", "message": str(e)}), 400

    @app.errorhandler(404)
    def not_found(e):
        return jsonify({"error": "Not Found"}), 404

    @app.errorhandler(500)
    def server_error(e):
        current_app.logger.exception("500 Internal Server Error")
        return jsonify({
            "error": "Internal Server Error",
            "message": "Unexpected error occurred"
        }), 500
