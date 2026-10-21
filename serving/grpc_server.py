import argparse
from concurrent import futures
from pathlib import Path
import sys
import time

import grpc

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serving import schema
from serving.metrics import Metrics
from serving.predictor import Predictor
from serving.proto import predict_pb2, predict_pb2_grpc


class HyTorchGrpcServicer(predict_pb2_grpc.HyTorchPredictorServicer):
    def __init__(self, predictor):
        self.predictor = predictor
        self.metrics = Metrics()

    def Ping(self, request, context):
        return predict_pb2.PingResponse(code=schema.OK, message="pong")

    def Health(self, request, context):
        return predict_pb2.HealthResponse(
            code=schema.OK,
            status="healthy" if self.predictor.loaded else "unhealthy",
            model_loaded=bool(self.predictor.loaded),
            model_name=self.predictor.model_name or "",
            model_version=self.predictor.model_version or "",
            weight_format=self.predictor.weight_format or "",
        )

    def Predict(self, request, context):
        started = time.perf_counter()
        request_id = request.request_id or None

        if not self.predictor.loaded:
            elapsed = _elapsed_ms(started)
            self.metrics.record(False, elapsed)
            return predict_pb2.PredictResponse(
                code=schema.MODEL_NOT_LOADED,
                message="model not loaded",
                request_id=request.request_id,
                time_ms=elapsed,
            )

        payload = {"request_id": request_id, "input": list(request.input)}
        ok, value = schema.validate_predict_request(payload, self.predictor.input_size or 0)
        if not ok:
            elapsed = _elapsed_ms(started)
            self.metrics.record(False, elapsed)
            return predict_pb2.PredictResponse(
                code=int(value["code"]),
                message=value["message"],
                request_id=value.get("request_id", "") or "",
                time_ms=elapsed,
            )

        try:
            result = self.predictor.predict(value)
        except Exception:
            elapsed = _elapsed_ms(started)
            self.metrics.record(False, elapsed)
            return predict_pb2.PredictResponse(
                code=schema.PREDICT_FAILED,
                message="model predict failed",
                request_id=request.request_id,
                time_ms=elapsed,
            )

        elapsed = _elapsed_ms(started)
        self.metrics.record(True, elapsed)
        return predict_pb2.PredictResponse(
            code=schema.OK,
            message="ok",
            request_id=request.request_id,
            prediction=result["prediction"],
            label=int(result["label"]),
            time_ms=elapsed,
        )


def create_grpc_server(predictor, max_workers=4):
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=max_workers))
    predict_pb2_grpc.add_HyTorchPredictorServicer_to_server(HyTorchGrpcServicer(predictor), server)
    return server


def _elapsed_ms(started):
    return round((time.perf_counter() - started) * 1000, 4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_json", required=True)
    parser.add_argument("--model_npz", required=True)
    parser.add_argument("--quantized", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=50051)
    parser.add_argument("--max_workers", type=int, default=4)
    args = parser.parse_args()

    predictor = Predictor(args.model_json, args.model_npz, quantized=args.quantized).load()
    server = create_grpc_server(predictor, max_workers=args.max_workers)
    address = f"{args.host}:{args.port}"
    bound_port = server.add_insecure_port(address)
    if bound_port == 0:
        raise RuntimeError(f"failed to bind gRPC server to {address}")
    server.start()
    print(f"HyTorch gRPC server listening on {address}")
    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        server.stop(0)


if __name__ == "__main__":
    main()
