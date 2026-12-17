"""
Sign Language Recognition (Characters) - browser app.

    python web_app.py        then open  http://localhost:5000

Recognition runs inside the browser (MediaPipe hand tracking plus the network
trained by train_landmarks.py), so it needs no TensorFlow and no internet.
"""
import mimetypes

from flask import Flask, render_template, send_file

import config

PORT = 5000
MODEL_PATH = config.MODEL_DIR / "landmark_model.json"

# Windows' registry may not know these types, and browsers insist on them.
mimetypes.add_type("text/javascript", ".mjs")
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("application/wasm", ".wasm")

app = Flask(__name__)


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/model.json")
def model():
    if not MODEL_PATH.exists():
        return "No model", 404
    return send_file(MODEL_PATH, max_age=0)


if __name__ == "__main__":
    print(f"Open  http://localhost:{PORT}  in your browser.  Ctrl+C stops the server.")
    app.run(host="127.0.0.1", port=PORT, threaded=True)
