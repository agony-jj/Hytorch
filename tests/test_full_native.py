"""Native profile contract: independent references, no acceptance tolerance changes."""
import numpy as np
import pytest
import torch
import hytorch as hy
import hytorch.functions as F
import hytorch.functions_conv as FC
from hytorch.backends.cuda import full_native as fn
from hytorch.backends.cuda import runtime as rt
from hytorch.optimizers import SGD,FreezeParam
from test_col2im_cuda import cp

def arr(cp,x):return cp.asarray(np.asarray(x,np.float32))
def host(cp,x):return cp.asnumpy(x)

@pytest.mark.parametrize('shape',[(3,5),(2,3,7),(),(0,3)])
@pytest.mark.parametrize('layout',['normal','reverse','broadcast'])
def test_elementwise_and_pack(cp,shape,layout):
 x=arr(cp,np.random.default_rng(1).normal(size=shape))
 if shape and layout=='reverse':x=x[...,::-1]
 if shape and layout=='broadcast' and x.size:x=cp.broadcast_to(x[...,0:1],shape)
 with fn.profile():
  for op,fun in [(1,np.add),(2,np.subtract),(3,np.multiply),(4,np.divide)]:
   y=fn.elementwise(x,op=op,scalar=.75)
   np.testing.assert_array_equal(host(cp,y),fun(host(cp,x),np.float32(.75)))
  np.testing.assert_array_equal(host(cp,fn.pack(x,True)),host(cp,x))

@pytest.mark.parametrize('shape,axes',[((3,5,7),(0,2)),((2,1,17),1),((1009,),None),((0,3),0),((3,0),1),((2,3),()),((),None)])
@pytest.mark.parametrize('keep',[False,True])
def test_reductions(cp,shape,axes,keep):
 x=arr(cp,np.random.default_rng(3).normal(size=shape))
 if shape:x=x[...,::-1]
 y=fn.reduce(x,axes,keep);ref=host(cp,x).astype('d').sum(axis=axes,keepdims=keep)
 np.testing.assert_allclose(host(cp,y),ref,atol=2e-5,rtol=2e-5)
 assert y.shape==ref.shape

@pytest.mark.parametrize('shape',[(65,63,67),(3,7,4097),(128,129,32)])
@pytest.mark.parametrize('transpose',[False,True])
def test_gemm_pack(cp,shape,transpose):
 m,n,k=shape;r=np.random.default_rng(6)
 a=arr(cp,r.normal(0,.1,(m,k)));b=arr(cp,r.normal(0,.1,(k,n)))
 if transpose:a=a[::-1,::-1];b=b[::-1,::-1]
 out=cp.empty((m,n),cp.float32)
 stream=cp.cuda.Stream(non_blocking=True);cp.cuda.get_current_stream().synchronize()
 with stream:
  with fn.profile():fn.gemm(a,b,out=out)
 stream.synchronize()
 np.testing.assert_allclose(host(cp,out),host(cp,a).astype('d')@host(cp,b).astype('d'),atol=2e-5,rtol=2e-4)
 with pytest.raises(ValueError):fn.gemm(a,b,out=a)

@pytest.mark.parametrize('op',[F.tanh,F.relu])
def test_activation_special(cp,op):
 a=np.array([0.,-0.,1e-45,-1e-45,1e-38,-1e-38,-np.inf,np.inf,np.nan,-3,.5],np.float32)
 xs=[]
 for native in [False,True]:
  x=hy.Variable(arr(cp,a));g=arr(cp,np.linspace(-1,1,len(a)))
  with fn.profile() if native else rt.backend():
   y=op(x);y.grad=hy.Variable(g);y.backward();xs.append((host(cp,y.data),host(cp,x.grad.data)))
 for a,b in zip(*xs):np.testing.assert_allclose(a,b,atol=2e-7,rtol=2e-6,equal_nan=True)

@pytest.mark.parametrize('shape,target', [((4,3),(4,3)),((4,3),(1,3)),((2,3,5),(5,)),((1,),(1,))])
def test_mse_and_linear(cp,shape,target):
 rng=np.random.default_rng(8);a=rng.normal(size=shape).astype('f');b=rng.normal(size=target).astype('f')
 x=hy.Variable(arr(cp,a));t=hy.Variable(arr(cp,b))
 with fn.profile():y=F.mean_square_error(x,t);y.backward()
 tx=torch.tensor(a,requires_grad=True);tt=torch.tensor(b,requires_grad=True);tl=((tx-tt)**2).sum()/np.broadcast_shapes(shape,target)[0];tl.backward()
 np.testing.assert_allclose(host(cp,y.data),tl.detach().numpy(),rtol=2e-6,atol=2e-6)
 for q,p in [(x,tx),(t,tt)]:np.testing.assert_allclose(host(cp,q.grad.data),p.grad.numpy(),rtol=2e-6,atol=2e-6)
 a=rng.normal(size=(5,13)).astype('f');b=rng.normal(size=(13,7)).astype('f');bias=rng.normal(size=(7,)).astype('f')
 x,w,c=[hy.Variable(arr(cp,q)) for q in (a,b,bias)]
 with fn.profile():z=F.tanh(F.linear_simple(x,w,c));z.sum().backward()
 tx,tw,tc=[torch.tensor(q,requires_grad=True) for q in (a,b,bias)];tz=torch.tanh(tx@tw+tc);tz.sum().backward()
 for q,p in [(x,tx),(w,tw),(c,tc)]:np.testing.assert_allclose(host(cp,q.grad.data),p.grad.numpy(),rtol=2e-4,atol=2e-5)

@pytest.mark.parametrize('shape,kernel,stride,pad',[((2,3,9,13),(3,5),(2,3),(1,2)),((1,2,7,8),(1,3),(1,2),(0,1)),((3,1,8,11),(2,2),(3,1),(1,0))])
@pytest.mark.parametrize('reverse',[False,True])
def test_convolution(cp,shape,kernel,stride,pad,reverse):
 rng=np.random.default_rng(10);a=rng.normal(0,.1,shape).astype('f');b=rng.normal(0,.1,(4,shape[1],*kernel)).astype('f');bias=rng.normal(0,.1,4).astype('f')
 x=hy.Variable(arr(cp,a));w=hy.Variable(arr(cp,b));c=hy.Variable(arr(cp,bias))
 if reverse:x.data=x.data[...,::-1];a=a[...,::-1].copy()
 with fn.profile():
  y=FC.conv2d(x,w,c,stride,pad);loss=(y*y).sum();loss.backward()
 tx,tw,tc=[torch.tensor(q,requires_grad=True) for q in (a,b,bias)];ty=torch.nn.functional.conv2d(tx,tw,tc,stride,pad);(ty*ty).sum().backward()
 np.testing.assert_allclose(host(cp,y.data),ty.detach().numpy(),atol=2e-6,rtol=2e-5)
 for q,p in [(x,tx),(w,tw),(c,tc)]:np.testing.assert_allclose(host(cp,q.grad.data),p.grad.numpy(),atol=2e-5,rtol=2e-4)
 # dWeight independently referenced in FP64.
 col=FC.im2col_array(a.astype('d'),kernel,stride,pad,True)
 ref=(2*host(cp,y.data).astype('d')).transpose(1,0,2,3).reshape(4,-1)@col
 np.testing.assert_allclose(host(cp,w.grad.data).reshape(4,-1),ref,atol=2e-5,rtol=2e-4)

@pytest.mark.parametrize('kernel,stride,pad',[((3,2),(1,2),(1,1)),((2,2),(2,2),(0,0)),((1,1),(3,2),(1,2))])
def test_pool(cp,kernel,stride,pad):
 rng=np.random.default_rng(13);a=rng.integers(-2,3,(2,3,7,11)).astype('f');a[0,0,2,3]=np.nan
 values=[]
 for native in [False,True]:
  x=hy.Variable(arr(cp,a)[...,::-1])
  with fn.profile() if native else rt.backend():
   y=FC.pooling(x,kernel,stride,pad);y.sum().backward();values.append((host(cp,y.data),host(cp,x.grad.data)))
 for a,b in zip(*values):np.testing.assert_array_equal(a,b)

@pytest.mark.parametrize('lr',[.001,.1,-0.,1.,np.float32(.5)])
@pytest.mark.parametrize('layout',['normal','reverse','alias'])
def test_sgd_bits(cp,lr,layout):
 rng=np.random.default_rng(42)
 bits=rng.integers(0,2**32,10003,dtype=np.uint32);a=bits.view('f');b=rng.integers(0,2**32,10003,dtype=np.uint32).view('f')
 a[:14]=[0.,-0.,1e-45,-1e-45,1e-38,-1e-38,1e30,-1e30,1.,-1.,np.inf,-np.inf,np.nan,1.1754944e-38]
 p=arr(cp,a);g=arr(cp,b)
 if layout=='reverse':p=p[::-1];g=g[::-1]
 if layout=='alias':g=p[::-1]
 expected=p.copy();expected-=lr*g
 fn.sgd(p,g,lr)
 actual=host(cp,p);expected=host(cp,expected);mask=~np.isnan(expected)
 np.testing.assert_array_equal(actual[mask].view('u4'),expected[mask].view('u4'))
 np.testing.assert_array_equal(np.isnan(actual),np.isnan(expected))

def test_safety_fallback_and_graph(cp):
 with fn.profile() as audit:
  with pytest.raises(fn.NativeUnsupported):F.exp(hy.Variable(cp.ones(3,cp.float64)))
  a=cp.arange(30,dtype=cp.float32).reshape(2,3,5)
  b=cp.arange(40,dtype=cp.float32).reshape(2,5,4)
  cp.testing.assert_array_equal(F.bmm(hy.Variable(a),b).data,a@b)
  with pytest.raises(fn.NativeUnsupported):F.tanh(hy.Variable(cp.ones(3,cp.float32))).backward(create_graph=True)
  x=arr(cp,[1,2]);
  with pytest.raises(ValueError):fn.elementwise(x,out=x)
  bad=cp.lib.stride_tricks.as_strided(x,shape=(10000,),strides=(4,))
  with pytest.raises(ValueError):fn.pack(bad)
 for xp in [np,cp]:
  for dtype in [np.float32,np.float64]:
   x=hy.Variable(xp.asarray([.2,.4],dtype=dtype))
   with fn.profile(strict=False) as audit:
    y=F.tanh(x).sum();y.backward(create_graph=True);gx=x.grad;x.cleargrad();gx.sum().backward()
   ref=-2*np.tanh([.2,.4])*(1-np.tanh([.2,.4])**2)
   np.testing.assert_allclose(hy.cuda.as_numpy(x.grad.data),ref,atol=2e-7,rtol=2e-6)
 with fn.profile():
  x=hy.Variable(arr(cp,[1,2]));y=(x*x).sum();y.backward();y.backward()
  np.testing.assert_array_equal(host(cp,x.grad.data),[4,8])
  x=hy.Variable(arr(cp,[1,2]),requires_grad=False);F.tanh(x).sum().backward();assert x.grad is None

@pytest.mark.parametrize('layout',['negative','zero','nonunit','transpose'])
def test_views_stream_repeated_and_sumto(cp,layout):
 a=arr(cp,np.random.default_rng(9).normal(size=(3,5,7)))
 if layout=='negative':a=a[:,::-1,::-1]
 if layout=='zero':a=cp.broadcast_to(a[:1],(3,5,7))
 if layout=='nonunit':a=a[:,:,::2]
 if layout=='transpose':a=a.transpose(2,0,1)
 cp.cuda.get_current_stream().synchronize();stream=cp.cuda.Stream(non_blocking=True)
 with stream,fn.profile():
  for _ in range(3):
   y=fn.elementwise(a,op=3,scalar=2);z=fn.sum_to(y,(1,1,a.shape[-1]));w=fn.reshape(a,(-1,))
 stream.synchronize()
 np.testing.assert_allclose(host(cp,z),(host(cp,a)*2).sum(axis=(0,1),keepdims=True),atol=2e-5,rtol=2e-5)
 np.testing.assert_array_equal(host(cp,w),host(cp,a).reshape(-1))

def test_sgd_hooks_and_safety(cp,monkeypatch):
 class Target:
  def __init__(self,ps):self.ps=ps
  def params(self):return iter(self.ps)
 a=hy.Parameter(arr(cp,[1,2,3]));b=hy.Parameter(arr(cp,[4,5,6]));a.grad=hy.Variable(arr(cp,[.2,.3,.4]));b.grad=hy.Variable(arr(cp,[.5,.6,.7]))
 o=SGD(.1).setup(Target([a,b]));o.add_hook(FreezeParam(a))
 with fn.profile():o.update()
 np.testing.assert_array_equal(host(cp,a.data),[1,2,3])
 ref=np.array([4,5,6],np.float32)-np.float32(.1)*np.array([.5,.6,.7],np.float32)
 np.testing.assert_array_equal(host(cp,b.data),ref)
 o.add_hook(lambda p:None)
 with fn.profile(),pytest.raises(fn.NativeUnsupported):o.update()
 class Custom(SGD):
  def update_one(self,p):p.data+=7
 with fn.profile(),pytest.raises(fn.NativeUnsupported):Custom().setup(Target([b])).update()
 with fn.profile(strict=False):Custom().setup(Target([b])).update()
 np.testing.assert_array_equal(host(cp,b.data),ref+7)
 with pytest.raises(TypeError):fn.sgd(b.data,b.grad.data.astype('d'),.1)
 with pytest.raises(fn.NativeUnsupported):fn.sgd(b.data,b.grad.data,np.float64(.1))
 monkeypatch.setattr(cp.cuda.runtime,'getDevice',lambda:17)
 with pytest.raises(ValueError):fn.pack(b.data)

def test_no_grad_and_unsupported_empty(cp):
 with fn.profile(),hy.no_grad():
  x=hy.Variable(arr(cp,[1,2]));y=F.tanh(x);assert y.creator is None
 with fn.profile():
  y=fn.gemm(cp.empty((3,0),cp.float32),cp.empty((0,4),cp.float32));np.testing.assert_array_equal(host(cp,y),np.zeros((3,4)))
  x=hy.Variable(cp.empty((0,3),cp.float32));t=hy.Variable(cp.empty((0,3),cp.float32));loss=F.mean_square_error(x,t);assert np.isnan(host(cp,loss.data))
  with pytest.raises(TypeError):F.mean_square_error(hy.Variable(arr(cp,1.)),arr(cp,2.))

def test_highorder_conv_and_pool(cp):
 # Nonstrict fallback must retain graph; second backward with nontrivial cotangent.
 rng=np.random.default_rng(12);a=rng.normal(0,.1,(1,2,5,7)).astype('f');w=rng.normal(0,.1,(3,2,3,2)).astype('f')
 for pool in [False,True]:
  values=[]
  for native in [False,True]:
   x=hy.Variable(arr(cp,a));v=hy.Variable(arr(cp,w))
   with fn.profile(strict=False) if native else rt.backend():
    y=FC.conv2d(x,v,pad=(1,0));y=FC.pooling(y,2,1) if pool else y
    (y*y).sum().backward(create_graph=True);g=x.grad;x.cleargrad();g.sum().backward()
   values.append(host(cp,x.grad.data))
  np.testing.assert_allclose(*values,atol=2e-5,rtol=2e-4)

@pytest.mark.parametrize('tile',[16,32])
@pytest.mark.parametrize('transpose_a,transpose_b',[(False,False),(False,True),(True,False),(True,True)])
def test_all_transposes_tiles(cp,tile,transpose_a,transpose_b):
 rng=np.random.default_rng(72);m,n,k=65,129,263
 a=arr(cp,rng.normal(0,.1,(k,m) if transpose_a else (m,k)))
 b=arr(cp,rng.normal(0,.1,(n,k) if transpose_b else (k,n)))
 if transpose_a:a=a.T
 if transpose_b:b=b.T
 with rt.backend(tile=tile),fn.profile():y=fn.gemm(a,b)
 np.testing.assert_allclose(host(cp,y),host(cp,a).astype('d')@host(cp,b).astype('d'),atol=2e-5,rtol=2e-4)

def test_dropout_strict_fails_before_random(cp,monkeypatch):
 import hytorch.layers as L
 x=hy.Variable(arr(cp,[1,2]))
 def forbidden(*args,**kwargs):raise AssertionError('CuPy random called')
 monkeypatch.setattr(cp.random,'rand',forbidden)
 with fn.profile():
  assert L.dropout(x,p=0) is x
  assert F.dropout(x,dropout_ratio=0) is x
  with pytest.raises(fn.NativeUnsupported):L.dropout(x,p=.5)
  with pytest.raises(fn.NativeUnsupported):F.dropout(x,dropout_ratio=.5)

@pytest.mark.parametrize('op,reference',[(F.sin,np.sin),(F.cos,np.cos),(F.exp,np.exp),(F.log,np.log),(lambda x:x**np.float32(1.5),lambda x:np.power(x,1.5))])
def test_additional_unary_fp64_reference(cp,op,reference):
 a=np.random.default_rng(81).uniform(.01,2,(7,37)).astype('f')
 with fn.profile():
  x=hy.Variable(arr(cp,a)[:,::-1]);y=op(x);y.sum().backward()
 ref=reference(a[:,::-1].astype('d'))
 np.testing.assert_allclose(host(cp,y.data),ref,atol=2e-7,rtol=2e-6)
 # Independent central differences in FP64 for the retained first-order graph.
 eps=1e-5;g=(reference(a[:,::-1].astype('d')+eps)-reference(a[:,::-1].astype('d')-eps))/(2*eps)
 np.testing.assert_allclose(host(cp,x.grad.data),g,atol=2e-6,rtol=2e-5)

@pytest.mark.parametrize('name',['Adam','MomentumSGD'])
def test_unsupported_optimizer_strict(cp,name):
 import hytorch.optimizers as optim
 class Target:
  def params(self):return iter([])
 with fn.profile(),pytest.raises(fn.NativeUnsupported):getattr(optim,name)().setup(Target()).update()
