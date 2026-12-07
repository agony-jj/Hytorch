"""Handwritten FP32 primitives and scoped auditing of built-in Functions and SGD."""
import ctypes as ct
from collections import Counter
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
import math
import operator
import numpy as np
from . import runtime as rt

_state = ContextVar('hytorch_full_native', default=None)
_operator_options = {'MatMul':'matmul','Linear':'matmul','Conv2d':'conv','Deconv2d':'conv',
                     'Conv2DGradW':'dweight','Pooling':'pool','Pooling2DGrad':'pool','Col2im':'col2im'}

class NativeUnsupported(RuntimeError):
    pass

@contextmanager
def profile(strict=True):
    """Scoped counters, no cached addresses/streams. Reentrant and exception-safe."""
    state = {'strict': bool(strict), 'counts': Counter()}
    token = _state.set(state)
    try:
        yield state['counts']
    finally:
        _state.reset(token)

def active():
    return _state.get() is not None

def record(op, backend='native', reason=''):
    state = _state.get()
    if state is not None:
        state['counts'][(op, backend, reason)] += 1
    if backend=='native' and rt.training_kernels_enabled():
        rt._counts['native_'+op]+=1

def fallback(op, reason, backend='cupy'):
    record(op, backend, reason)
    if backend=='cupy' and rt.training_kernels_enabled():
        rt._counts['fallback_'+op]+=1
    state = _state.get()
    if state and state['strict']:
        raise NativeUnsupported(f'strict native: {op}: {reason}')
    return NotImplemented

def eligible(op, *arrays):
    if not active() and not rt.training_kernels_enabled():
        return False
    from hytorch import cuda
    valid = [x for x in arrays if x is not None]
    if not valid or any(cuda.get_array_module(x) is np for x in valid):
        fallback(op, 'CPU input', 'numpy'); return False
    if any(x.dtype != np.float32 for x in valid):
        fallback(op, 'only FP32 is declared'); return False
    if any(x.ndim>8 for x in valid):
        fallback(op, 'rank exceeds native metadata'); return False
    return True

@contextmanager
def backward_context(create_graph):
    if create_graph and (active() or rt.training_kernels_enabled()):
        fallback('backward', 'create_graph uses the existing differentiable backend')
        token = _state.set(None)
        try:
            with rt.backend():
                yield
        finally:
            _state.reset(token)
    else:
        yield

class Meta(ct.Structure):
    _fields_ = [('size',ct.c_int64),('shape',ct.c_int64*8),
                ('a_stride',ct.c_int64*8),('b_stride',ct.c_int64*8),
                ('ndim',ct.c_int32),('split',ct.c_int32),('op',ct.c_int32),
                ('reserved',ct.c_int32),('scalar',ct.c_float),('padding',ct.c_int32)]
assert ct.sizeof(Meta)==224 and Meta.scalar.offset==216

def _lib():
    lib=rt.load_library()
    if not getattr(lib,'_full_native_bound',False):
        p=ct.c_void_p; m=ct.POINTER(Meta); i=ct.c_int
        for name,args in {
            'hy_elementwise':[p,p,p,m,p], 'hy_reduce':[p,p,m,p],
            'hy_sgd_tensor':[p,p,m,ct.c_float,p],
            'hy_pool_backward':[p,p,p]+[i]*12+[p],
        }.items():
            f=getattr(lib,name);f.argtypes=args;f.restype=i
        lib._full_native_bound=True
    return lib

def _call(name,*args):
    import cupy as cp
    lib=_lib();status=getattr(lib,name)(*args,cp.cuda.get_current_stream().ptr)
    if status:raise RuntimeError(f'{name}: {lib.hy_cuda_error(status).decode()}')
    record(name)

def validate(x, dtype=np.float32):
    import cupy as cp
    if not isinstance(x,cp.ndarray) or x.dtype!=dtype:raise TypeError(f'native requires {dtype} CuPy array')
    if x.device.id!=cp.cuda.runtime.getDevice():raise ValueError('array must belong to current device')
    if x.ndim>8:raise NativeUnsupported('native supports at most 8 dimensions')
    if any(s%x.itemsize for s in x.strides):raise ValueError('non-integral element strides')
    if x.size:
        lo=sum(min(0,(d-1)*s) for d,s in zip(x.shape,x.strides))
        hi=sum(max(0,(d-1)*s) for d,s in zip(x.shape,x.strides))+x.itemsize
        if max(abs(lo),abs(hi),x.size)>2**63-1:raise ValueError('int64 address overflow')
        root=x
        while isinstance(root.base,cp.ndarray):root=root.base
        root_lo=sum(min(0,(d-1)*s) for d,s in zip(root.shape,root.strides))
        root_hi=sum(max(0,(d-1)*s) for d,s in zip(root.shape,root.strides))+root.itemsize
        if x.data.ptr+lo<root.data.ptr+root_lo or x.data.ptr+hi>root.data.ptr+root_hi:
            raise ValueError("view exceeds base tensor")
        mem=x.data.mem
        if x.data.ptr+lo<mem.ptr or x.data.ptr+hi>mem.ptr+mem.size:raise ValueError('view exceeds allocation')
    return x

def _meta(shape,a=None,b=None,op=0,scalar=0):
    shape=tuple(operator.index(d) for d in shape)
    if len(shape)>8 or min(shape,default=0)<0 or math.prod(shape)>2**63-1:raise ValueError('unsupported shape')
    m=Meta();m.size=math.prod(shape);m.ndim=len(shape);m.op=op;m.scalar=scalar
    m.shape[:len(shape)]=shape
    for x,field in [(a,m.a_stride),(b,m.b_stride)]:
        if x is None:continue
        validate(x)
        if x.ndim>len(shape):raise ValueError('broadcast rank mismatch')
        dims=(1,)*(len(shape)-x.ndim)+x.shape
        strides=(0,)*(len(shape)-x.ndim)+x.strides
        for d,(sx,sy,st) in enumerate(zip(dims,shape,strides)):
            if sx!=sy and sx!=1:raise ValueError('broadcast shape mismatch')
            field[d]=0 if sx==1 else st//4
    return m

def elementwise(a=None,b=None,*,op=0,scalar=0,shape=None,out=None):
    import cupy as cp
    if shape is None:shape=np.broadcast_shapes(*(x.shape for x in (a,b) if x is not None))
    m=_meta(shape,a,b,op,scalar)
    if out is None:out=cp.empty(shape,np.float32)
    else:
        validate(out)
        if out.shape!=tuple(shape) or not out.flags.c_contiguous:raise ValueError('out shape/layout mismatch')
        if any(x is not None and cp.may_share_memory(x,out) for x in (a,b)):raise ValueError('out overlaps input')
    if m.size:_call('hy_elementwise',rt._ptr(a),rt._ptr(b),out.data.ptr,ct.byref(m))
    return out

def pack(x,force=False):
    validate(x)
    return x if x.flags.c_contiguous and not force else elementwise(x)

def reshape(x,shape):
    # Never ask CuPy to reshape a non-contiguous view: that can launch copy kernels.
    return pack(x).reshape(shape)

def fill(shape,value):
    return elementwise(op=9,scalar=value,shape=shape)

def gemm(a,b,out=None):
    import cupy as cp
    validate(a);validate(b)
    if a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[0]:raise ValueError('GEMM expects (M,K)@(K,N)')
    if out is not None:
        validate(out)
        if cp.may_share_memory(out,a) or cp.may_share_memory(out,b):raise ValueError('out overlaps input')
        if out.shape!=(a.shape[0],b.shape[1]) or not out.flags.c_contiguous:raise ValueError('out shape/layout mismatch')
    if not a.size or not b.size:
        return elementwise(shape=(a.shape[0],b.shape[1]),op=9,scalar=0,out=out)
    result=rt.gemm(pack(a),pack(b),out=out,tile=rt.current_config()['tile'])
    record('GEMM');return result

def reduce(x,axis=None,keepdims=False):
    import cupy as cp
    validate(x)
    if axis is None:axes=tuple(range(x.ndim))
    else:
        raw=(axis,) if isinstance(axis,(int,np.integer)) else tuple(axis)
        if any(operator.index(a)<-x.ndim or operator.index(a)>=x.ndim for a in raw):raise ValueError('axis out of bounds')
        axes=tuple(operator.index(a)%x.ndim for a in raw)
        if len(set(axes))!=len(axes):raise ValueError('duplicate axis')
    outer=tuple(d for d in range(x.ndim) if d not in axes)
    v=x.transpose(outer+axes);m=_meta(v.shape,v);m.split=len(outer)
    shape=tuple(1 if d in axes else x.shape[d] for d in range(x.ndim)) if keepdims else tuple(x.shape[d] for d in outer)
    out=cp.empty(shape,np.float32)
    if not x.size:return elementwise(op=9,scalar=0,shape=shape,out=out)
    if out.size:_call('hy_reduce',x.data.ptr,out.data.ptr,ct.byref(m))
    return out

def sum_to(x,shape):
    shape=tuple(shape)
    if len(shape)>x.ndim:raise ValueError('sum_to rank mismatch')
    lead=x.ndim-len(shape)
    if any(a!=b and b!=1 for a,b in zip(x.shape[lead:],shape)):raise ValueError('sum_to shape mismatch')
    axes=tuple(range(lead))+tuple(lead+i for i,d in enumerate(shape) if d==1)
    return reshape(reduce(x,axes,True),shape)

def im2col(x,kernel,stride=1,pad=0,to_matrix=True):
    import cupy as cp
    x=pack(x);g=rt._geometry(x,kernel,stride,pad)
    n,c,h,w,kh,kw,sh,sw,ph,pw,oh,ow=g
    shape=(n*oh*ow,c*kh*kw);rt._shape_ok(shape)
    col=cp.empty(shape,np.float32)
    rt._call('hy_im2col',x.data.ptr,col.data.ptr,*g);record('im2col')
    return col if to_matrix else col.reshape(n,oh,ow,c,kh,kw).transpose(0,3,4,5,1,2)

def conv(x,w,b,stride,pad):
    result=rt.conv2d(x,w,b,stride,pad,variant='im2col',tile=rt.current_config()['tile'])
    record('conv');return result

def dweight(x,gy,kernel,stride,pad):
    col=im2col(x,kernel,stride,pad)
    n,c,h,w,kh,kw,sh,sw,ph,pw,oh,ow=rt._geometry(x,kernel,stride,pad)
    if gy.ndim!=4 or gy.shape[0]!=n or gy.shape[2:]!=(oh,ow):raise ValueError('dWeight gy shape mismatch')
    gm=reshape(gy.transpose(1,0,2,3),(gy.shape[1],-1))
    return gemm(gm,col).reshape(gy.shape[1],c,kh,kw)

def deconv(x,w,b,stride,pad,outsize):
    from hytorch.utils import pair,get_deconv_outsize
    n,oc,oh,ow=x.shape;wc,ic,kh,kw=w.shape;sh,sw=pair(stride);ph,pw=pair(pad)
    if oc!=wc:raise ValueError('deconv channels mismatch')
    h,wi=pair(outsize) if outsize is not None else (get_deconv_outsize(oh,kh,sh,ph),get_deconv_outsize(ow,kw,sw,pw))
    gm=reshape(x.transpose(0,2,3,1),(n*oh*ow,oc))
    col=gemm(gm,reshape(w,(oc,ic*kh*kw)))
    col=col.reshape(n,oh,ow,ic,kh,kw).transpose(0,3,4,5,1,2)
    y=rt.col2im(col,(n,ic,h,wi),stride,pad);record('col2im')
    return y if b is None else elementwise(y,reshape(b,(1,ic,1,1)),op=1)

def pool_backward(gy,indexes,input_shape,kernel,stride,pad):
    import cupy as cp
    from hytorch.utils import pair
    gy=pack(gy);validate(indexes,np.int64)
    if not indexes.flags.c_contiguous or indexes.shape!=gy.shape:raise ValueError('pool indexes shape/layout mismatch')
    n,c,h,w=input_shape;kh,kw=pair(kernel);sh,sw=pair(stride);ph,pw=pair(pad)
    if min(n,c,h,w,kh,kw,sh,sw)<=0 or min(ph,pw)<0:raise ValueError('pool geometry')
    oh=(h+2*ph-kh)//sh+1;ow=(w+2*pw-kw)//sw+1
    rt._shape_ok(input_shape)
    if gy.shape!=(n,c,oh,ow):raise ValueError('pool gy shape mismatch')
    out=cp.empty(input_shape,np.float32)
    _call('hy_pool_backward',gy.data.ptr,indexes.data.ptr,out.data.ptr,n,c,h,w,kh,kw,sh,sw,ph,pw,oh,ow)
    return out

def sgd(p,g,lr):
    import cupy as cp
    validate(p);validate(g)
    if type(lr) not in (float,int,np.float32):raise NativeUnsupported('SGD lr must be Python float/int or np.float32')
    if p.shape!=g.shape:raise ValueError('SGD shapes differ')
    # Sufficient condition for unique writable addresses (including reversed views).
    span=4
    for stride,dim in sorted((abs(s),d) for s,d in zip(p.strides,p.shape) if d>1):
        if stride<span:raise NativeUnsupported('SGD output has overlapping elements')
        span+=(dim-1)*stride
    # Legacy multiply materializes its result before subtraction; snapshot aliases.
    if cp.may_share_memory(p,g):g=pack(g,force=True)
    m=_meta(p.shape,p,g)
    if p.size:_call('hy_sgd_tensor',p.data.ptr,g.data.ptr,ct.byref(m),float(lr))

def dispatch(f,xs):
    if not (active() or rt.training_kernels_enabled()):return NotImplemented
    name=type(f).__name__
    hard_labels=type(f).__module__=='hytorch.functions' and name=='SoftmaxCrossEntropy'
    if not eligible(name,*(xs[:1] if hard_labels else xs)):return NotImplemented
    if type(f).__module__ not in ('hytorch.core','hytorch.functions','hytorch.functions_conv'):
        return fallback(name,'custom Function not declared native')
    option=_operator_options.get(name)
    if option and rt.training_kernels_enabled() and rt._config.get()[option]=='cupy':
        return fallback(name,'CuPy selected for '+option)
    x=xs[0]
    if name in ('Add','Sub','Mul','Div'):
        f.x0_shape,f.x1_shape=x.shape,xs[1].shape
        y=elementwise(x,xs[1],op={'Add':1,'Sub':2,'Mul':3,'Div':4}[name])
    elif name in ('Neg','Pow','ReLU','Tanh','Exp','Log','Sin','Cos'):
        y=elementwise(x,op={'Neg':5,'Pow':6,'ReLU':7,'Tanh':8,'Exp':12,'Log':13,'Sin':14,'Cos':15}[name],scalar=getattr(f,'c',0))
    elif name=='Reshape':f.x_shape=x.shape;y=reshape(x,f.shape)
    elif name=='Transpose':y=x.transpose(f.axes)
    elif name=='BroadcastTo':
        import cupy as cp
        f.x_shape=x.shape;y=cp.broadcast_to(x,f.shape)
    elif name in ('Sum','SumTo'):
        f.x_shape=x.shape;y=reduce(x,f.axis,f.keepdims) if name=='Sum' else sum_to(x,f.shape)
    elif name in ('MatMul','Linear') and rt.training_kernels_enabled():
        if rt.selected("matmul",x,xs[1]) is None:
            return fallback(name,'unsupported matrix shape')
        y=f.forward(*xs)
    elif name=='BatchMatMul':
        if (not x.size or x.ndim!=3 or xs[1].ndim!=3 or not xs[1].size or
                x.shape[0]!=xs[1].shape[0] or x.shape[1]>65535*16 or
                not hasattr(rt.load_library(),'hy_bmm')):
            return fallback(name,'unsupported batched GEMM')
        y=rt.batch_gemm(x,xs[1])
    elif name in ('MatMul','Linear'):
        y=gemm(x,xs[1])
        if name=='Linear' and xs[2] is not None:y=elementwise(y,xs[2],op=1)
    elif name in ('Conv2d','Conv2DGradW','Deconv2d') and rt.training_kernels_enabled() and x.size:
        y=f.forward(*xs)
    elif name=='Conv2d':y=conv(x,xs[1],xs[2],f.stride,f.pad)
    elif name=='Conv2DGradW':y=dweight(x,xs[1],f.kernel_size,f.stride,f.pad)
    elif name=='Deconv2d':y=deconv(x,xs[1],xs[2],f.stride,f.pad,f.outsize)
    elif name=='Pooling':
        y,f.indexes=rt.max_pool2d(x,f.kernel_size,f.stride,f.pad)
        rt._counts['path_pool_native']+=1
    elif name=='BatchNorm':
        from hytorch import Config
        import cupy as cp
        if (not x.size or x.ndim not in (2,4) or not hasattr(rt.load_library(),'hy_batchnorm')
                or any(v.shape!=(x.shape[1],) for v in xs[1:])
                or any(not isinstance(v,cp.ndarray) or v.shape!=(x.shape[1],) or v.dtype!=np.float32 or not v.flags.c_contiguous
                       or v.device.id!=x.device.id for v in (f.avg_mean,f.avg_var))):
            return fallback(name,'native BatchNorm unavailable')
        n,c=x.shape[:2]; spatial=x.size//(n*c)
        f.batch_training=Config.train
        f.batch_mean=cp.empty(c,cp.float32) if Config.train else f.avg_mean
        f.inv_std=cp.empty(c,cp.float32) if Config.train else None
        x,gamma,beta=rt._arrays(*xs)
        y=cp.empty_like(x)
        rt._call('hy_batchnorm',x.data.ptr,gamma.data.ptr,beta.data.ptr,f.avg_mean.data.ptr,
                 f.avg_var.data.ptr,f.batch_mean.data.ptr,rt._ptr(f.inv_std),y.data.ptr,
                 n,c,spatial,f.decay,f.eps,int(Config.train))
        if not Config.train and Config.enable_backprop:
            f.inv_std=elementwise(elementwise(f.avg_var,op=1,scalar=f.eps),op=6,scalar=-0.5)
        rt._counts['batchnorm_native']+=1
    elif name=='AveragePooling':
        from hytorch.utils import pair
        kh,kw=pair(f.kernel_size)
        f.input_shape=x.shape
        if (kh,kw)==x.shape[2:] and pair(f.pad)==(0,0):
            total=reduce(x,(2,3),True)
        else:
            total=reduce(im2col(x,f.kernel_size,f.stride,f.pad,False),(2,3))
        y=elementwise(total,op=4,scalar=kh*kw)
        rt._counts['average_pool_native']+=1
    elif name=='Pooling2DGrad':y=pool_backward(x,f.indexes,f.input_shape,f.kernel_size,f.stride,f.pad)
    elif name=='Im2col':
        f.input_shape=x.shape;y=im2col(x,f.kernel_size,f.stride,f.pad,f.to_matrix)
    elif name=='Col2im':
        from hytorch.utils import pair
        col=x
        if f.to_matrix:
            n,c,h,w=f.input_shape;kh,kw=pair(f.kernel_size);sh,sw=pair(f.stride);ph,pw=pair(f.pad)
            oh=(h+2*ph-kh)//sh+1;ow=(w+2*pw-kw)//sw+1
            col=reshape(x,(n,oh,ow,c,kh,kw)).transpose(0,3,4,5,1,2)
        y=rt.col2im(col,f.input_shape,f.stride,f.pad)
    elif hard_labels:
        import cupy as cp
        t=xs[1]
        if (not isinstance(t,cp.ndarray) or t.dtype not in (np.int32,np.int64) or x.ndim!=2
                or not x.size or t.size!=x.shape[0] or t.device.id!=x.device.id
                or not hasattr(rt.load_library(),'hy_cross_entropy')):
            return fallback(name,'native cross entropy requires FP32 logits and integer class indices')
        n,classes=x.shape
        x=pack(x);t=cp.ascontiguousarray(t);rows=cp.empty(n,cp.float32);f.slope=cp.empty_like(x)
        rt._call('hy_cross_entropy',x.data.ptr,t.data.ptr,rows.data.ptr,f.slope.data.ptr,n,classes,int(t.dtype==np.int64))
        y=elementwise(reduce(rows),op=4,scalar=n)
    elif name=='MeanSquareError':
        diff=elementwise(x,xs[1],op=2);n=len(diff)  # preserves scalar TypeError
        square=elementwise(diff,diff,op=3)
        y=elementwise(reduce(square),op=4,scalar=n)
    else:return fallback(name,'operator has no audited native implementation')
    record(name);return y

def backward(f,gys):
    from hytorch import Variable,Config
    if not (active() or rt.training_kernels_enabled()) or Config.enable_backprop:return NotImplemented
    name=type(f).__name__
    if name not in ('ReLU','Tanh','MeanSquareError','BatchNorm','AveragePooling','SoftmaxCrossEntropy'):return NotImplemented
    gy=gys[0].data
    if name=='SoftmaxCrossEntropy':
        if not hasattr(f,'slope') or not eligible(name+'.backward',gy):return NotImplemented
        record(name+'.backward')
        return Variable(elementwise(f.slope,elementwise(gy,op=4,scalar=len(f.slope)),op=3))
    arrays=[v.data for v in f.inputs]+[gy]
    if not eligible(name+'.backward',*arrays):return NotImplemented
    if name=='ReLU' and rt.training_kernels_enabled() and rt._config.get()['relu_backward']=='original':
        return fallback(name+'.backward','original ReLU gradient selected')
    if name=='BatchNorm':
        import cupy as cp
        if not getattr(f,'batch_training',False):return NotImplemented
        x,gamma,_=arrays[:3];n,c=x.shape[:2]
        x,gamma,gy=rt._arrays(x,gamma,gy)
        gx=cp.empty_like(x);dg=cp.empty_like(gamma);db=cp.empty_like(gamma)
        rt._call('hy_batchnorm_backward',x.data.ptr,gamma.data.ptr,gy.data.ptr,f.batch_mean.data.ptr,
                 f.inv_std.data.ptr,gx.data.ptr,dg.data.ptr,db.data.ptr,n,c,x.size//(n*c))
        rt._counts['batchnorm_backward_native']+=1
        result=tuple(Variable(v) for v in (gx,dg,db))
    elif name=='AveragePooling':
        from hytorch.utils import pair
        import cupy as cp
        kh,kw=pair(f.kernel_size)
        if (kh,kw)!=f.input_shape[2:] or pair(f.pad)!=(0,0):return NotImplemented
        result=Variable(pack(cp.broadcast_to(elementwise(gy,op=4,scalar=kh*kw),f.input_shape)))
    elif name=='ReLU':
        x=f.inputs[0].data
        # Full profile matches CuPy FTZ for subnormal comparisons/multiplication.
        # The original rt.relu_backward fusion remains unchanged for mixed mode.
        out=elementwise(x,gy,op=10)
        result=Variable(out)
    elif name=='Tanh':result=Variable(elementwise(f.outputs[0]().data,gy,op=11))
    else:
        a,b=(v.data for v in f.inputs);diff=elementwise(a,b,op=2)
        grad=elementwise(elementwise(gy,diff,op=3),op=3,scalar=2.0/len(diff))
        ga=sum_to(grad,a.shape) if grad.shape!=a.shape else grad
        gb=elementwise(grad,op=5)
        if gb.shape!=b.shape:gb=sum_to(gb,b.shape)
        result=(Variable(ga),Variable(gb))
    record(name+'.backward');return result
