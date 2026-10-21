import argparse
import json

import requests


class ServingClient:
    def __init__(self, base_url, timeout=3):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def ping(self):
        return self._get("/ping")

    def health(self):
        return self._get("/health")

    def predict(self, input_data, request_id=None):
        payload = {"request_id": request_id, "input": input_data}
        return self._post("/predict", payload)

    def _get(self, path):
        response = requests.get(self.base_url + path, timeout=self.timeout)
        response.raise_for_status()
        return response.json()

    def _post(self, path, payload):
        response = requests.post(self.base_url + path, json=payload, timeout=self.timeout)
        response.raise_for_status()
        return response.json()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--request_id", default=None)
    parser.add_argument("--timeout", type=float, default=3)
    args = parser.parse_args()

    input_data = json.loads(args.input)
    if args.url.rstrip("/").endswith("/predict"):
        base_url = args.url.rsplit("/predict", 1)[0]
    else:
        base_url = args.url
    client = ServingClient(base_url, timeout=args.timeout)
    print(json.dumps(client.predict(input_data, args.request_id), ensure_ascii=False))


if __name__ == "__main__":
    main()
