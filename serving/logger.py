import logging


def get_logger(name="serving"):
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(
            "[%(asctime)s] %(levelname)s %(message)s"
        ))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


def log_request(logger, request_id, path, status, input_shape, time_ms, error=None):
    logger.info(
        "request_id=%s path=%s status=%s time_ms=%.4f input_shape=%s error=%s",
        request_id,
        path,
        status,
        time_ms,
        input_shape,
        error,
    )

