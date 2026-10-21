# Generated-style gRPC bindings for serving/proto/predict.proto.

import grpc

from serving.proto import predict_pb2 as serving_dot_proto_dot_predict__pb2


class HyTorchPredictorStub(object):
    def __init__(self, channel):
        self.Ping = channel.unary_unary(
            "/hytorch.serving.v1.HyTorchPredictor/Ping",
            request_serializer=serving_dot_proto_dot_predict__pb2.PingRequest.SerializeToString,
            response_deserializer=serving_dot_proto_dot_predict__pb2.PingResponse.FromString,
        )
        self.Health = channel.unary_unary(
            "/hytorch.serving.v1.HyTorchPredictor/Health",
            request_serializer=serving_dot_proto_dot_predict__pb2.HealthRequest.SerializeToString,
            response_deserializer=serving_dot_proto_dot_predict__pb2.HealthResponse.FromString,
        )
        self.Predict = channel.unary_unary(
            "/hytorch.serving.v1.HyTorchPredictor/Predict",
            request_serializer=serving_dot_proto_dot_predict__pb2.PredictRequest.SerializeToString,
            response_deserializer=serving_dot_proto_dot_predict__pb2.PredictResponse.FromString,
        )


class HyTorchPredictorServicer(object):
    def Ping(self, request, context):
        context.set_code(grpc.StatusCode.UNIMPLEMENTED)
        context.set_details("Method not implemented!")
        raise NotImplementedError("Method not implemented!")

    def Health(self, request, context):
        context.set_code(grpc.StatusCode.UNIMPLEMENTED)
        context.set_details("Method not implemented!")
        raise NotImplementedError("Method not implemented!")

    def Predict(self, request, context):
        context.set_code(grpc.StatusCode.UNIMPLEMENTED)
        context.set_details("Method not implemented!")
        raise NotImplementedError("Method not implemented!")


def add_HyTorchPredictorServicer_to_server(servicer, server):
    rpc_method_handlers = {
        "Ping": grpc.unary_unary_rpc_method_handler(
            servicer.Ping,
            request_deserializer=serving_dot_proto_dot_predict__pb2.PingRequest.FromString,
            response_serializer=serving_dot_proto_dot_predict__pb2.PingResponse.SerializeToString,
        ),
        "Health": grpc.unary_unary_rpc_method_handler(
            servicer.Health,
            request_deserializer=serving_dot_proto_dot_predict__pb2.HealthRequest.FromString,
            response_serializer=serving_dot_proto_dot_predict__pb2.HealthResponse.SerializeToString,
        ),
        "Predict": grpc.unary_unary_rpc_method_handler(
            servicer.Predict,
            request_deserializer=serving_dot_proto_dot_predict__pb2.PredictRequest.FromString,
            response_serializer=serving_dot_proto_dot_predict__pb2.PredictResponse.SerializeToString,
        ),
    }
    generic_handler = grpc.method_handlers_generic_handler(
        "hytorch.serving.v1.HyTorchPredictor",
        rpc_method_handlers,
    )
    server.add_generic_rpc_handlers((generic_handler,))
