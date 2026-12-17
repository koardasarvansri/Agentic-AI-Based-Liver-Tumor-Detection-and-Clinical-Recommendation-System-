import os
import uuid

from flask import Flask, jsonify, render_template, request
from PIL import Image

from agents.liver_agent import LiverAgent
from config import PREDICTED_OUTPUT_FOLDER, UPLOAD_FOLDER
from ml.segmentation import allowed_file, predict_mask

# ------------------------------
# Flask setup
# ------------------------------
app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["PREDICTED_OUTPUT_FOLDER"] = PREDICTED_OUTPUT_FOLDER
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
os.makedirs(app.config["PREDICTED_OUTPUT_FOLDER"], exist_ok=True)

agent = LiverAgent()
sessions: dict[str, dict] = {}


def _get_session(session_id: str | None) -> tuple[str, dict]:
    if not session_id or session_id not in sessions:
        session_id = uuid.uuid4().hex
        sessions[session_id] = {
            "history": [],
            "image_filepath": None,
            "prediction_filename": None,
        }
    return session_id, sessions[session_id]


# ------------------------------
# Pages
# ------------------------------
def _home_context() -> dict:
    """Numbers and lists for the Home / Guide pages. Never raises: the pages still render without the Studio layer."""
    ctx = {"cards": [], "n_ready": 0, "n_models": 0, "samples": [], "n_runs": 0, "n_cases": 0, "prep": None}
    try:
        from extensions.studio import bootstrap, store
        from extensions.studio.backends import REGISTRY
        from extensions.studio.modelinfo import catalogue
        from extensions.studio.routes import video_samples
        rows = [r for r in REGISTRY.status() if r["available"] or r["key"] != "nnunet"]
        ctx["cards"] = [c for c in catalogue(rows) if c["key"] != "nnunet" or c["ready"]]
        ctx["n_ready"] = sum(1 for r in rows if r["available"])
        ctx["n_models"] = len(rows)
        ctx["samples"] = video_samples()
        ctx["n_runs"] = len(store.list_runs(limit=100000, only_ok=True))
        ctx["n_cases"] = len(store.list_cases())
        ctx["prep"] = bootstrap.banner()
    except Exception as e:                      # noqa: BLE001
        print(f"[home] stats unavailable: {e}")
    return ctx


@app.route("/")
def index():
    return render_template("index.html", **_home_context())


@app.route("/guide")
def guide():
    from extensions.studio.modelinfo import GLOSSARY
    return render_template("guide.html", glossary=GLOSSARY, **_home_context())


@app.route("/about")
def about():
    return render_template("about.html", **_home_context())


@app.route("/assistant")
def assistant():
    return render_template("assistant.html")


# ------------------------------
# Legacy ML route (unchanged behavior)
# ------------------------------
@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return render_template("index.html", error="No file part")
    file = request.files["file"]
    if file.filename == "":
        return render_template("index.html", error="No selected file")
    if file and allowed_file(file.filename):
        filename = f"input_{uuid.uuid4().hex}.png"
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(filepath)

        try:
            image = Image.open(filepath).convert("RGB")
            prediction_path = predict_mask(image)
            prediction_filename = os.path.basename(prediction_path)

            return render_template(
                "results.html",
                filename=filename,
                prediction_filename=prediction_filename,
                agent_summary=None,
            )
        except RuntimeError as e:
            return render_template("index.html", error=str(e))
        except Exception as e:
            return render_template("index.html", error=f"Error processing image: {e}")
    else:
        return render_template(
            "index.html",
            error="Invalid file type. Please upload an image (png, jpg, jpeg, gif).",
        )


# ------------------------------
# Agent API
# ------------------------------
@app.route("/api/health")
def api_health():
    ollama_status = agent.check_connection()
    return jsonify(
        {
            "ok": True,
            "ollama": ollama_status,
            "model": agent.model,
        }
    )


@app.route("/api/upload", methods=["POST"])
def api_upload():
    if "file" not in request.files:
        return jsonify({"ok": False, "error": "No file part"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"ok": False, "error": "No selected file"}), 400
    if not allowed_file(file.filename):
        return jsonify({"ok": False, "error": "Invalid file type"}), 400

    session_id, session = _get_session(request.form.get("session_id"))

    filename = f"input_{uuid.uuid4().hex}.png"
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)
    session["image_filepath"] = filepath

    return jsonify(
        {
            "ok": True,
            "session_id": session_id,
            "filename": filename,
            "image_url": f"/static/uploads/{filename}",
        }
    )


@app.route("/api/chat", methods=["POST"])
def api_chat():
    data = request.get_json(silent=True) or {}
    message = (data.get("message") or "").strip()
    if not message:
        return jsonify({"ok": False, "error": "Message is required"}), 400

    session_id, session = _get_session(data.get("session_id"))

    try:
        result = agent.run(
            user_message=message,
            history=session.get("history"),
            image_filepath=session.get("image_filepath"),
            prediction_filename=session.get("prediction_filename"),
        )
    except Exception as e:
        return jsonify(
            {
                "ok": False,
                "error": f"Agent error: {e}. Is Ollama running? Try: ollama serve",
            }
        ), 503

    session["history"] = result.get("messages", [])

    payload = {
        "ok": True,
        "session_id": session_id,
        "reply": result.get("reply", ""),
        "tool_steps": result.get("tool_steps", []),
    }

    seg = result.get("segmentation")
    if seg and seg.get("ok"):
        session["prediction_filename"] = seg.get("prediction_filename")
        payload["segmentation"] = {
            "upload_filename": seg.get("upload_filename"),
            "prediction_filename": seg.get("prediction_filename"),
            "upload_url": seg.get("upload_url"),
            "prediction_url": seg.get("prediction_url"),
        }

    return jsonify(payload)


# ------------------------------
# EXTENSION LAYER (additive) - quantification, overlay, reports, cases, evaluation
# Remove this block to return to the original behaviour; nothing else depends on it.
# ------------------------------
try:
    from extensions import register_extensions

    register_extensions(app)
except Exception as _ext_err:  # the original app keeps working even if this fails
    print(f"[extensions] NOT loaded: {_ext_err}")


# ------------------------------
# Run Flask app
# ------------------------------
if __name__ == "__main__":
    print("Starting Flask app on http://127.0.0.1:5000/")
    print(f"Agent model: {agent.model} via Ollama")
    app.run(host="0.0.0.0", port=5000, debug=True, use_reloader=False)   # no reloader: it would start model preparation twice
