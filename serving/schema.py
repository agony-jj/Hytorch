OK = 0
INVALID_INPUT = 4001
INVALID_DIMENSION = 4002
NON_JSON_REQUEST = 4003
PREDICT_FAILED = 5001
MODEL_NOT_LOADED = 5002
INTERNAL_ERROR = 5003


def success_response(request_id=None, data=None, message="ok"):
    return {
        "code": OK,
        "message": message,
        "request_id": request_id,
        "data": {} if data is None else data,
    }


def error_response(code, message, request_id=None, data=None):
    response = {
        "code": code,
        "message": message,
    }
    if request_id is not None:
        response["request_id"] = request_id
    if data is not None:
        response["data"] = data
    return response


def validate_predict_request(payload, expected_input_size):
    if payload is None:
        return False, error_response(NON_JSON_REQUEST, "request body must be JSON")
    request_id = payload.get("request_id") if isinstance(payload, dict) else None
    if not isinstance(payload, dict):
        return False, error_response(INVALID_INPUT, "invalid input: request must be an object", request_id)
    if "input" not in payload:
        return False, error_response(INVALID_INPUT, "invalid input: missing input field", request_id)
    input_data = payload["input"]
    if not isinstance(input_data, list) or not input_data:
        return False, error_response(
            INVALID_INPUT,
            "invalid input: input must be a non-empty numeric list",
            request_id,
        )
    values = []
    for item in input_data:
        if not isinstance(item, (int, float)) or isinstance(item, bool):
            return False, error_response(
                INVALID_INPUT,
                "invalid input: input must contain only numbers",
                request_id,
            )
        values.append(float(item))
    if len(values) != expected_input_size:
        return False, error_response(
            INVALID_DIMENSION,
            f"invalid input dimension: expected {expected_input_size}, got {len(values)}",
            request_id,
        )
    return True, values

