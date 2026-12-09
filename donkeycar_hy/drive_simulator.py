"""Serve HyTorch steering weights to the Udacity Unity simulator on port 4567."""
import argparse
import base64
from io import BytesIO

import cupy as cp
import eventlet
import eventlet.wsgi
import numpy as np
from PIL import Image
import socketio

from hytorch import no_grad, test_mode
from hytorch.backends.cuda.runtime import dispatch_stats
from hytorch.models import ResNet50
from donkeycar_hy.model import DonkeyNet


def preprocess(encoded):
    image = Image.open(BytesIO(base64.b64decode(encoded))).convert("RGB")
    image = image.crop((0,40,image.width,image.height)).resize((200,66),Image.Resampling.BILINEAR)
    pixels = np.asarray(image,dtype=np.float32)/127.5-1
    return cp.asarray(pixels.transpose(2,0,1)[None])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights",required=True)
    parser.add_argument("--architecture",choices=("resnet50","donkey"),default="resnet50")
    parser.add_argument("--port",type=int,default=4567)
    parser.add_argument("--speed",type=float,default=10)
    args = parser.parse_args()
    model = ResNet50(out_size=1) if args.architecture=="resnet50" else DonkeyNet(dropout_rate=0)
    model.load_weights(args.weights)
    model.to_gpu()
    with test_mode(), no_grad():
        model(cp.zeros((1,3,66,200),dtype=cp.float32))
    cp.cuda.get_current_stream().synchronize()
    print("Loaded",args.architecture,"handwritten dispatch",dispatch_stats(),flush=True)
    sio = socketio.Server(async_mode="eventlet")

    def control(sid,steering,throttle):
        sio.emit("steer",data={"steering_angle":str(steering),"throttle":str(throttle)},room=sid)

    @sio.on("connect")
    def connect(sid,environ):
        print("Simulator connected",sid,environ["QUERY_STRING"],flush=True)
        control(sid,0,0)

    @sio.on("telemetry")
    def telemetry(sid,data):
        if not data:
            sio.emit("manual",data={},room=sid)
            return
        x = preprocess(data["image"])
        with test_mode(), no_grad():
            steering = float(model(x).data.item())
        steering = float(np.clip(steering,-1,1))
        speed = float(data["speed"])
        throttle = float(np.clip(1-steering**2-(speed/args.speed)**2,-1,1))
        control(sid,steering,throttle)
        print(f"speed={speed:.2f} steering={steering:.5f} throttle={throttle:.3f}",flush=True)

    app = socketio.WSGIApp(sio)
    print(f"Listening on 127.0.0.1:{args.port}",flush=True)
    eventlet.wsgi.server(eventlet.listen(("127.0.0.1",args.port)),app,log_output=False)


if __name__=="__main__":
    main()
