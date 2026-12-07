"""Real CUDA tests: skipped on Mac; required by scripts/validate_cuda.py."""
import os
import numpy as np
import pytest
from hytorch import Variable
import hytorch.functions as F
from hytorch.functions_conv import conv2d, pooling, conv2d_cpu_tensordot_array
from hytorch.backends.cuda import backend, dispatch_stats
from hytorch.backends.cuda.runtime import gemm, load_library, max_pool2d


@pytest.fixture(scope="module")
def cp():
    try:
        import cupy
        if cupy.cuda.runtime.getDeviceCount() < 1:
            raise RuntimeError("No CUDA device")
        cupy.cuda.Device(int(os.environ.get("HYTORCH_TEST_DEVICE","0"))).use()
    except Exception as e:
        if os.environ.get("HYTORCH_REQUIRE_CUDA")=="1":
            pytest.fail(f"Required GPU unavailable: {e}")
        pytest.skip(f"CUDA NOT EXECUTED: {e}")
    load_library()  # GPU with missing/stale library must fail, not skip.
    return cupy


def test_default_gpu_operators_and_explicit_cupy(cp):
    x = cp.arange(12, dtype=cp.float32).reshape(3, 4)
    w = cp.arange(20, dtype=cp.float32).reshape(4, 5)
    dispatch_stats(reset=True)
    a, b = Variable(x), Variable(w)
    y = F.matmul(a, b)
    y.sum().backward()
    cp.testing.assert_allclose(y.data, x @ w)
    cp.testing.assert_allclose(a.grad.data, cp.ones_like(y.data) @ w.T)
    assert dispatch_stats()["backward_gemm_shared"] == 2
    with backend():
        cp.testing.assert_allclose(F.matmul(x, w).data, y.data)
    assert dispatch_stats()["path_matmul_default_forward"] == 1
    mixed = w.astype(cp.float64)
    cp.testing.assert_allclose(F.matmul(x, mixed).data, x @ mixed)
    assert dispatch_stats()["matmul_fallback_cpu_or_dtype"] == 1


def test_donkey_graph_updates_and_gradients(cp):
    from donkeycar_hy.model import DonkeyNet
    from hytorch import no_grad
    from hytorch.optimizers import SGD
    from autopilot.training_builder.loaders.outputs import ConfiguredTrainer

    rng = np.random.default_rng(42)
    frames = os.environ.get("HYTORCH_UDACITY_TEST_FRAMES")
    if frames:
        from donkeycar_hy.tub_dataset import DonkeyDataset
        dataset = DonkeyDataset(frames)
        images, labels = zip(*(dataset[i] for i in range(12)))
    else:
        images = rng.uniform(-1, 1, (12, 3, 66, 200))
        labels = rng.uniform(-1, 1, (12, 1))
    x, t = (cp.asarray(np.asarray(a, dtype=np.float32)) for a in (images, labels))

    def trajectory(handwritten, capture=False):
        model = DonkeyNet(dropout_rate=0)
        cp.random.seed(42)
        model.to_gpu()
        with no_grad():
            model(x[:4])
        optimizer = SGD(.001, backend="native" if handwritten else "legacy")
        trainer = ConfiguredTrainer(model, optimizer, F.mean_square_error)
        trainer.handwritten, trainer.graphs = handwritten, {}
        params = {}
        model._flatten_params(params)
        values = {}
        native = dict(matmul="shared", conv="im2col", col2im="native", dweight="packed",
                      relu_backward="fused", training_kernels=True)
        with backend(**(native if handwritten else {})):
            for i in (0, 4, 8):
                step = trainer.training_step if capture else trainer._eager_step
                y, loss = step(x[i:i+4], t[i:i+4])
                values[i, "prediction"] = y.data.get()
                values[i, "loss"] = loss.data.get()
                for name in sorted(params):
                    values[i, name + ".grad"] = params[name].grad.data.get()
                    values[i, name] = params[name].data.get()
        return values

    with cp.cuda.Stream(non_blocking=False):
        reference = trajectory(False)
        eager = trajectory(True)
        replay = trajectory(True, capture=True)
    for (i, name), expected in reference.items():
        actual = replay[i, name]
        np.testing.assert_allclose(actual, eager[i, name], rtol=2e-4, atol=2e-5, err_msg=name)
        # Independent FP32 convolutions may round across a ReLU zero. Use the
        # existing conv-gradient tolerance, keeping the tight bound on SGD updates.
        atol = 2e-3 if name.startswith("conv") and name.endswith(".grad") else 2e-5
        np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=atol, err_msg=name)


@pytest.mark.parametrize("shape",[(1,1,1),(17,31,23),(35,65,19),(32,32,32)])
@pytest.mark.parametrize("variant",["basic","blocked","shared"])
@pytest.mark.parametrize("tile",[16,32])
def test_gemm_rectangular_and_current_stream(cp,shape,variant,tile):
    m,k,n=shape
    rng=np.random.default_rng(123)
    a=rng.normal(size=(m,k)).astype(np.float32)
    b=rng.normal(size=(k,n)).astype(np.float32)
    stream=cp.cuda.Stream(non_blocking=True)
    with stream:
        da,db=cp.asarray(a),cp.asarray(b)
        actual=gemm(da,db,variant,tile)
        # Consumer on same non-default stream tests producer/consumer ordering.
        actual=actual+np.float32(.125)
        stream.synchronize()
        result=cp.asnumpy(actual)
    np.testing.assert_allclose(result,a@b+.125,atol=2e-5,rtol=2e-5)


def test_gemm_views_and_alias_rejection(cp):
    a=cp.arange(35,dtype=cp.float32).reshape(5,7).T
    b=cp.ones((5,3),cp.float32)
    np.testing.assert_allclose(cp.asnumpy(gemm(a,b)),cp.asnumpy(a@b),atol=1e-5)
    with pytest.raises(TypeError):
        gemm(a.astype(cp.float64),b)
    square=cp.ones((3,3),cp.float32)
    with pytest.raises(ValueError,match="overlap"):
        gemm(square,square,out=square)


@pytest.mark.parametrize("shape",[(64,64,64),(65,67,71),(127,129,193),(128,256,192)])
@pytest.mark.parametrize("tile",[16,32])
def test_gemm_register_tiles_and_tails(cp,shape,tile):
    m,k,n=shape
    rng=np.random.default_rng(93)
    a=rng.normal(size=(m,k)).astype(np.float32)
    b=rng.normal(size=(k,n)).astype(np.float32)
    with cp.cuda.Stream(non_blocking=True) as stream:
        da,db=cp.asarray(a),cp.asarray(b)
        out=cp.full((m,n),cp.nan,dtype=cp.float32)
        actual=gemm(da,db,"shared",tile,out=out)
        assert actual is out
        original=gemm(da,db,"basic",tile)
        stream.synchronize()
        host=cp.asnumpy(actual)
        np.testing.assert_array_equal(host,cp.asnumpy(original))
    np.testing.assert_allclose(host,a.astype(np.float64)@b.astype(np.float64),
                               atol=5e-5,rtol=2e-5)


@pytest.mark.parametrize("variant",["direct","im2col"])
@pytest.mark.parametrize("bias",[False,True])
@pytest.mark.parametrize("stride,pad",[((1,1),(0,0)),((2,1),(1,2))])
def test_conv_forward_backward(cp,variant,bias,stride,pad):
    rng=np.random.default_rng(1)
    arrays=[rng.normal(size=s).astype(np.float32) for s in [(2,3,9,8),(5,3,3,2),(5,)]]
    outputs=[]
    for mode in ("cupy",variant):
        x,w,b=[Variable(cp.asarray(a)) for a in arrays]
        with backend(conv=mode):
            y=conv2d(x,w,b if bias else None,stride,pad)
            loss=(y*y).sum()
            loss.backward()
            cp.cuda.get_current_stream().synchronize()
        outputs.append([cp.asnumpy(v) for v in [y.data,x.grad.data,w.grad.data]+([b.grad.data] if bias else [])])
    for actual,expected in zip(outputs[1],outputs[0]):
        np.testing.assert_allclose(actual,expected,atol=2e-3,rtol=2e-4)
    reference=conv2d_cpu_tensordot_array(arrays[0],arrays[1],arrays[2] if bias else None,stride,pad)
    np.testing.assert_allclose(outputs[1][0],reference,atol=1e-4,rtol=1e-4)


@pytest.mark.parametrize("pad",[0,1])
def test_pool_ties_negative_padding_backward(cp,pad):
    a=-np.ones((2,3,5,7),np.float32)
    a[:,:,1:3,2:4]=2
    outputs=[]
    for mode in ("cupy","native"):
        x=Variable(cp.asarray(a))
        with backend(pool=mode):
            y=pooling(x,(3,2),stride=(1,2),pad=pad)
            y.sum().backward()
            cp.cuda.get_current_stream().synchronize()
            outputs.append((cp.asnumpy(y.data),cp.asnumpy(x.grad.data)))
    for actual,expected in zip(outputs[1],outputs[0]):
        np.testing.assert_array_equal(actual,expected)


def test_pool_nan_propagates_first_index(cp):
    a=cp.asarray([[[[1.,np.nan],[np.nan,3.]]]],dtype=cp.float32)
    y,indexes=max_pool2d(a,2,2)
    assert np.isnan(cp.asnumpy(y)).all()
    assert int(indexes.item())==1


def test_default_conv_exceeding_gemm_row_grid(cp):
    import hytorch.functions_conv as FC
    x = cp.ones((1, 1, 1024, 1024), dtype=cp.float32)
    w = cp.full((1, 1, 1, 1), 2, dtype=cp.float32)
    dispatch_stats(reset=True)
    with backend(conv="im2col"):
        y = FC.conv2d(Variable(x), Variable(w))
    assert bool(cp.all(y.data == 2))
    assert dispatch_stats().get("conv_direct") == 1


@pytest.mark.parametrize("shape,filters,kernel,stride,pad,paths",[
    ((2,4,25,29),7,(3,2),(1,1),(1,1),("conv_few_channels","input_columns_batched","dweight_images")),
    ((3,9,21,38),17,(3,5),(1,2),(1,2),("conv_strip","input_columns","dweight_images")),
    ((3,33,12,17),65,(3,3),(2,2),(1,1),("conv_im2col","input_columns_batched","col2im_dense")),
])
def test_dense_convolution_dispatch(cp,shape,filters,kernel,stride,pad,paths):
    rng=np.random.default_rng(61)
    x0,w0,b0=(cp.asarray(rng.normal(0,.1,s).astype('f'))
              for s in (shape,(filters,shape[1],*kernel),(filters,)))
    with backend():
        upstream=conv2d(x0,w0,b0,stride,pad).shape
    gy=cp.asarray(rng.normal(0,.1,upstream).astype('f'))
    values=[]
    dispatch_stats(reset=True)
    from contextlib import nullcontext
    for scope in (backend(),nullcontext()):
        with scope:
            x,w,b=Variable(x0),Variable(w0),Variable(b0)
            y=conv2d(x,w,b,stride,pad);y.grad=Variable(gy);y.backward()
            values.append((y.data,x.grad.data,w.grad.data,b.grad.data))
    for actual,ref in zip(values[1],values[0]):
        cp.testing.assert_allclose(actual,ref,atol=2e-5,rtol=2e-4)
    counts=dispatch_stats()
    assert counts["dweight_packed"] == 1
    assert all(counts[k]>0 for k in paths)


def test_classification_graph_replays_with_new_labels(cp):
    from hytorch.backends.cuda.runtime import handwritten_backend
    from autopilot.training_builder.loaders.outputs import ConfiguredTrainer
    from hytorch import models, no_grad
    from hytorch.optimizers import SGD
    with cp.cuda.Stream(non_blocking=True):
        x=cp.arange(20,dtype=cp.float32).reshape(4,5)/20
        labels=cp.arange(4,dtype=cp.int64)%3
        outputs=[]
        dispatch_stats(reset=True)
        for mode in ('cupy','eager','graph'):
            model=models.MLP((3,));model.to_gpu()
            with no_grad():model(x)
            layer=model.layers[0]
            layer.W.data.fill(.02);layer.b.data.fill(0)
            trainer=ConfiguredTrainer(model,SGD(.01,backend='native').setup(model),F.softmax_cross_entropy)
            trainer.handwritten=mode=='graph';trainer.graphs={}
            with backend() if mode=='cupy' else handwritten_backend():
                for i in range(4):
                    _,loss=trainer.training_step(x,(labels+i)%3)
            outputs.append((cp.asnumpy(loss.data),cp.asnumpy(layer.W.data)))
        for values in outputs[1:]:
            for actual,ref in zip(values,outputs[0]):
                np.testing.assert_allclose(actual,ref,rtol=1e-6,atol=1e-7)
        assert dispatch_stats()['graph_replays']==3


def test_eval_batch_norm_uses_frozen_statistics_for_gradients(cp):
    from hytorch import test_mode
    x=Variable(cp.arange(48,dtype=cp.float32).reshape(2,3,2,4)/32)
    gamma=cp.asarray([.5,1,2],dtype=cp.float32)
    mean=cp.asarray([.2,.4,.6],dtype=cp.float32)
    var=cp.asarray([.4,.9,1.6],dtype=cp.float32)
    with test_mode():
        y=F.batch_norm(x,gamma,cp.zeros_like(gamma),mean,var)
        (y*y).sum().backward(create_graph=True)
    factor=(gamma/cp.sqrt(var+2e-5)).reshape(1,3,1,1)
    cp.testing.assert_allclose(x.grad.data,2*y.data*factor,rtol=2e-6,atol=1e-6)
    grad=x.grad;x.cleargrad();grad.sum().backward()
    cp.testing.assert_allclose(x.grad.data,cp.broadcast_to(2*factor**2,x.shape),rtol=2e-6,atol=1e-6)


def test_framework_linear_forward_native_backward_original(cp):
    rng=np.random.default_rng(5)
    a=rng.normal(size=(3,7)).astype(np.float32)
    b=rng.normal(size=(7,5)).astype(np.float32)
    x,w=Variable(cp.asarray(a)),Variable(cp.asarray(b))
    dispatch_stats(reset=True)
    with backend(matmul="shared"):
        y=F.linear(x,w)
        y.sum().backward()
        cp.cuda.get_current_stream().synchronize()
    np.testing.assert_allclose(cp.asnumpy(y.data),a@b,atol=1e-5)
    np.testing.assert_allclose(cp.asnumpy(x.grad.data),np.ones((3,5))@b.T,atol=1e-5)
    np.testing.assert_allclose(cp.asnumpy(w.grad.data),a.T@np.ones((3,5)),atol=1e-5)
    assert dispatch_stats().get("gemm_shared")==1
