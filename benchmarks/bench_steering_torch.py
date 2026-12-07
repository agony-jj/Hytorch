"""Compare PyTorch FP32 SGD on the Udacity Runner's batches, metrics and callbacks."""
import argparse
from pathlib import Path

import cupy as cp
import torch

from autopilot.training_builder.train import build_training_program, load_training_config
from benchmarks.bench_cuda_training import snapshot, torch_model
from hytorch import Variable, no_grad


class TorchSteering:
    def __init__(self, program):
        with no_grad():
            program.model(cp.zeros((1, 3, 66, 200), dtype=cp.float32))
        self.net = torch_model("donkey", snapshot(program.model)).cuda()
        self.optimizer = torch.optim.SGD(self.net.parameters(), lr=program.optimizer.lr)
        self.graphs = {}
        self.epoch = None

    def params(self):
        # Feed the same epoch-end weight and gradient diagnostics as HyTorch.
        for p in self.net.parameters():
            view = Variable(cp.from_dlpack(p.detach()))
            if p.grad is not None:
                view.grad = Variable(cp.from_dlpack(p.grad))
            yield view

    @torch.no_grad()
    def __call__(self, x):
        return Variable(cp.from_dlpack(self.net(torch.from_dlpack(x.data))))

    def _step(self, x, t):
        self.optimizer.zero_grad(set_to_none=True)
        y = self.net(x)
        loss = torch.nn.functional.mse_loss(y, t)
        loss.backward()
        self.optimizer.step()
        return y.detach(), loss.detach()

    def train_batch(self, images, targets, epoch):
        if epoch != self.epoch:
            self.graphs.clear()
            self.epoch = epoch
        x, t = torch.from_dlpack(images), torch.from_dlpack(targets)
        key = x.shape
        if key not in self.graphs:
            self.graphs[key] = None
            y, loss = self._step(x, t)
        else:
            if self.graphs[key] is None:
                inputs = x.clone(), t.clone()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    outputs = self._step(*inputs)
                self.graphs[key] = graph, inputs, outputs
            graph, inputs, (y, loss) = self.graphs[key]
            inputs[0].copy_(x)
            inputs[1].copy_(t)
            graph.replay()
        return Variable(cp.from_dlpack(y)), Variable(cp.from_dlpack(loss))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    config = load_training_config(args.config)
    program = build_training_program(config, run_dir=args.run_dir)
    if not program.handwritten_steering:
        parser.error("Use the GPU DonkeyNet FP32 SGD steering configuration")
    trainer = program.create_trainer()
    stream = cp.cuda.Stream(non_blocking=False)
    with stream, torch.cuda.stream(torch.cuda.ExternalStream(stream.ptr)):
        trainer.model = TorchSteering(program)
        trainer.training_step = lambda x, t: trainer.model.train_batch(x, t, trainer.monitor_epoch)
        loaders = program.dataloaders
        trainer.fit(loaders.train, loaders.validation, epochs=program.plan.epochs)
        test = trainer.evaluate(loaders.test) if program.plan.test_after_fit else {}
        program.outputs.recorder.save_summary(trainer.history[-1], test=test, updates=trainer.global_step)


if __name__ == "__main__":
    main()
