import argparse
from pathlib import Path
import sys
import time

from flask import Flask, jsonify, redirect, render_template, request, url_for

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serving import schema
from serving.logger import get_logger, log_request
from serving.metrics import Metrics
from serving.predictor import Predictor


def create_app(predictor):
    app = Flask(__name__)
    metrics = Metrics()
    logger = get_logger()

    @app.get("/")
    def index():
        return redirect(url_for("demo"))

    @app.get("/demo")
    def demo():
        return render_template("demo.html")

    @app.get("/ping")
    def ping():
        return jsonify({"code": schema.OK, "message": "pong"})

    @app.get("/health")
    def health():
        return jsonify({
            "code": schema.OK,
            "status": "healthy" if predictor.loaded else "unhealthy",
            "model_loaded": predictor.loaded,
            "model_name": predictor.model_name,
            "model_version": predictor.model_version,
            "weight_format": predictor.weight_format,
        })

    @app.get("/metrics")
    def metrics_route():
        return jsonify({
            "code": schema.OK,
            "message": "ok",
            **metrics.snapshot(),
        })

    @app.post("/predict")
    def predict():
        started = time.perf_counter()
        payload = request.get_json(silent=True) if request.is_json else None
        request_id = payload.get("request_id") if isinstance(payload, dict) else None
        expected_size = predictor.input_size if predictor.input_size is not None else 0

        if not predictor.loaded:
            elapsed = _elapsed_ms(started)
            metrics.record(False, elapsed)
            response = schema.error_response(
                schema.MODEL_NOT_LOADED,
                "model not loaded",
                request_id,
            )
            log_request(logger, request_id, request.path, 503, None, elapsed, "model not loaded")
            return jsonify(response), 503

        ok, value = schema.validate_predict_request(payload, expected_size)
        if not ok:
            elapsed = _elapsed_ms(started)
            metrics.record(False, elapsed)
            status = 400 if value["code"] < 5000 else 500
            log_request(logger, request_id, request.path, status, None, elapsed, value["message"])
            return jsonify(value), status

        try:
            result = predictor.predict(value)
        except Exception as e:
            elapsed = _elapsed_ms(started)
            metrics.record(False, elapsed)
            response = schema.error_response(
                schema.PREDICT_FAILED,
                "model predict failed",
                request_id,
            )
            log_request(logger, request_id, request.path, 500, (len(value),), elapsed, str(e))
            return jsonify(response), 500

        elapsed = _elapsed_ms(started)
        metrics.record(True, elapsed)
        log_request(logger, request_id, request.path, 200, (len(value),), elapsed)
        return jsonify({
            "code": schema.OK,
            "message": "ok",
            "request_id": request_id,
            "prediction": result["prediction"],
            "label": result["label"],
            "time_ms": elapsed,
        })

    return app


def _elapsed_ms(started):
    return round((time.perf_counter() - started) * 1000, 4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_json", required=True)
    parser.add_argument("--model_npz", required=True)
    parser.add_argument("--quantized", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    predictor = Predictor(args.model_json, args.model_npz, quantized=args.quantized).load()
    app = create_app(predictor)
    app.run(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
