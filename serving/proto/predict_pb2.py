# Generated-style module for serving/proto/predict.proto.
# Kept in source so grpc_tools is not required at runtime.

from google.protobuf import descriptor as _descriptor
from google.protobuf import descriptor_pb2 as _descriptor_pb2
from google.protobuf import descriptor_pool as _descriptor_pool
from google.protobuf.internal import builder as _builder


def _field(name, number, label, field_type, type_name=None):
    field = _descriptor_pb2.FieldDescriptorProto()
    field.name = name
    field.number = number
    field.label = label
    field.type = field_type
    if type_name is not None:
        field.type_name = type_name
    return field


def _message(name, fields):
    msg = _descriptor_pb2.DescriptorProto()
    msg.name = name
    msg.field.extend(fields)
    return msg


def _method(name, input_type, output_type):
    method = _descriptor_pb2.MethodDescriptorProto()
    method.name = name
    method.input_type = input_type
    method.output_type = output_type
    return method


_L_OPTIONAL = _descriptor_pb2.FieldDescriptorProto.Label.Value("LABEL_OPTIONAL")
_L_REPEATED = _descriptor_pb2.FieldDescriptorProto.Label.Value("LABEL_REPEATED")
_T_BOOL = _descriptor_pb2.FieldDescriptorProto.Type.Value("TYPE_BOOL")
_T_DOUBLE = _descriptor_pb2.FieldDescriptorProto.Type.Value("TYPE_DOUBLE")
_T_FLOAT = _descriptor_pb2.FieldDescriptorProto.Type.Value("TYPE_FLOAT")
_T_INT32 = _descriptor_pb2.FieldDescriptorProto.Type.Value("TYPE_INT32")
_T_STRING = _descriptor_pb2.FieldDescriptorProto.Type.Value("TYPE_STRING")

_file = _descriptor_pb2.FileDescriptorProto()
_file.name = "serving/proto/predict.proto"
_file.package = "hytorch.serving.v1"
_file.syntax = "proto3"
_file.message_type.extend(
    [
        _message("PingRequest", []),
        _message(
            "PingResponse",
            [
                _field("code", 1, _L_OPTIONAL, _T_INT32),
                _field("message", 2, _L_OPTIONAL, _T_STRING),
            ],
        ),
        _message("HealthRequest", []),
        _message(
            "HealthResponse",
            [
                _field("code", 1, _L_OPTIONAL, _T_INT32),
                _field("status", 2, _L_OPTIONAL, _T_STRING),
                _field("model_loaded", 3, _L_OPTIONAL, _T_BOOL),
                _field("model_name", 4, _L_OPTIONAL, _T_STRING),
                _field("model_version", 5, _L_OPTIONAL, _T_STRING),
                _field("weight_format", 6, _L_OPTIONAL, _T_STRING),
            ],
        ),
        _message(
            "PredictRequest",
            [
                _field("request_id", 1, _L_OPTIONAL, _T_STRING),
                _field("input", 2, _L_REPEATED, _T_FLOAT),
            ],
        ),
        _message(
            "PredictResponse",
            [
                _field("code", 1, _L_OPTIONAL, _T_INT32),
                _field("message", 2, _L_OPTIONAL, _T_STRING),
                _field("request_id", 3, _L_OPTIONAL, _T_STRING),
                _field("prediction", 4, _L_REPEATED, _T_FLOAT),
                _field("label", 5, _L_OPTIONAL, _T_INT32),
                _field("time_ms", 6, _L_OPTIONAL, _T_DOUBLE),
            ],
        ),
    ]
)

_service = _descriptor_pb2.ServiceDescriptorProto()
_service.name = "HyTorchPredictor"
_service.method.extend(
    [
        _method("Ping", ".hytorch.serving.v1.PingRequest", ".hytorch.serving.v1.PingResponse"),
        _method("Health", ".hytorch.serving.v1.HealthRequest", ".hytorch.serving.v1.HealthResponse"),
        _method("Predict", ".hytorch.serving.v1.PredictRequest", ".hytorch.serving.v1.PredictResponse"),
    ]
)
_file.service.append(_service)

DESCRIPTOR = _descriptor_pool.Default().AddSerializedFile(_file.SerializeToString())

_globals = globals()
_builder.BuildMessageAndEnumDescriptors(DESCRIPTOR, _globals)
_builder.BuildTopDescriptorsAndMessages(DESCRIPTOR, "serving.proto.predict_pb2", _globals)
if not _descriptor._USE_C_DESCRIPTORS:
    DESCRIPTOR._loaded_options = None
