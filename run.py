from app import create_app

app = create_app()

# Show routes on startup
print(">>> ROUTES LOADED:")
for r in app.url_map.iter_rules():
    print(" -", r)

if __name__ == "__main__":
    app.run()
