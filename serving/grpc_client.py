import argparse
import json

import grpc

from serving.proto import predict_pb2, predict_pb2_grpc


class GrpcServingClient:
    def __init__(self, target, timeout=3):
        self.target = target
        self.timeout = timeout
        self.channel = grpc.insecure_channel(target)
        self.stub = predict_pb2_grpc.HyTorchPredictorStub(self.channel)

    def ping(self):
        response = self.stub.Ping(predict_pb2.PingRequest(), timeout=self.timeout)
        return {
            "code": response.code,
            "message": response.message,
        }

    def health(self):
        response = self.stub.Health(predict_pb2.HealthRequest(), timeout=self.timeout)
        return {
            "code": response.code,
            "status": response.status,
            "model_loaded": response.model_loaded,
            "model_name": response.model_name,
            "model_version": response.model_version,
            "weight_format": response.weight_format,
        }

    def predict(self, input_data, request_id=None):
        request = predict_pb2.PredictRequest(
            request_id="" if request_id is None else str(request_id),
            input=[float(x) for x in input_data],
        )
        response = self.stub.Predict(request, timeout=self.timeout)
        return {
            "code": response.code,
            "message": response.message,
            "request_id": response.request_id,
            "prediction": list(response.prediction),
            "label": response.label,
            "time_ms": response.time_ms,
        }

    def close(self):
        return self.channel.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--request_id", default=None)
    parser.add_argument("--timeout", type=float, default=3)
    args = parser.parse_args()

    input_data = json.loads(args.input)
    client = GrpcServingClient(args.target, timeout=args.timeout)
    print(json.dumps(client.predict(input_data, args.request_id), ensure_ascii=False))
    client.close()


if __name__ == "__main__":
    main()
