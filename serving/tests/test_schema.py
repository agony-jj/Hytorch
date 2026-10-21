from serving import schema


def test_validate_predict_request_accepts_numeric_input():
    ok, value = schema.validate_predict_request(
        {"request_id": "abc001", "input": [1, 2.5, 3, 4]},
        expected_input_size=4,
    )

    assert ok is True
    assert value == [1.0, 2.5, 3.0, 4.0]


def test_validate_predict_request_rejects_missing_input():
    ok, error = schema.validate_predict_request({}, expected_input_size=4)

    assert ok is False
    assert error["code"] == schema.INVALID_INPUT
    assert "input" in error["message"]


def test_validate_predict_request_rejects_empty_input():
    ok, error = schema.validate_predict_request({"input": []}, expected_input_size=4)

    assert ok is False
    assert error["code"] == schema.INVALID_INPUT


def test_validate_predict_request_rejects_non_numeric_input():
    ok, error = schema.validate_predict_request(
        {"input": ["a", "b"]},
        expected_input_size=4,
    )

    assert ok is False
    assert error["code"] == schema.INVALID_INPUT


def test_validate_predict_request_rejects_wrong_dimension():
    ok, error = schema.validate_predict_request({"input": [1, 2]}, expected_input_size=4)

    assert ok is False
    assert error["code"] == schema.INVALID_DIMENSION


def test_validate_predict_request_rejects_non_json_payload():
    ok, error = schema.validate_predict_request(None, expected_input_size=4)

    assert ok is False
    assert error["code"] == schema.NON_JSON_REQUEST


def test_success_response_uses_uniform_shape():
    response = schema.success_response(request_id="abc", data={"x": 1})

    assert response == {
        "code": schema.OK,
        "message": "ok",
        "request_id": "abc",
        "data": {"x": 1},
    }
