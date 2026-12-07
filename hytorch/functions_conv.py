import numpy as np
from hytorch import cuda, Variable, Config
from hytorch.core import Function, as_variable
from hytorch.utils import pair, get_conv_outsize, get_deconv_outsize
from hytorch.functions import linear, broadcast_to, sum
from hytorch.backends.cpu.gemm import gemm as cpu_gemm


# =============================================================================
# [simple version] conv2d_simple / pooling_simple
# =============================================================================
def conv2d_simple(x, W, b=None, stride=1, pad=0):
    x, W = as_variable(x), as_variable(W)

    Weight = W
    N, C, H, W = x.shape
    OC, C, KH, KW = Weight.shape
    SH, SW = pair(stride)
    PH, PW = pair(pad)
    OH = get_conv_outsize(H, KH, SH, PH)
    OW = get_conv_outsize(W, KW, SW, PW)

    col = im2col(x, (KH, KW), stride, pad, to_matrix=True)
    Weight = Weight.reshape(OC, -1).transpose()
    t = linear(col, Weight, b)
    y = t.reshape(N, OH, OW, OC).transpose(0, 3, 1, 2)
    return y


def pooling_simple(x, kernel_size, stride=1, pad=0):
    x = as_variable(x)

    N, C, H, W = x.shape
    KH, KW = pair(kernel_size)
    PH, PW = pair(pad)
    SH, SW = pair(stride)
    OH = get_conv_outsize(H, KH, SH, PH)
    OW = get_conv_outsize(W, KW, SW, PW)

    col = im2col(x, kernel_size, stride, pad, to_matrix=True)
    col = col.reshape(-1, KH * KW)
    y = col.max(axis=1)
    y = y.reshape(N, OH, OW, C).transpose(0, 3, 1, 2)
    return y


# =============================================================================
#  conv2d / deconv2d
# =============================================================================
class Conv2d(Function):
    def __init__(self, stride=1, pad=0):
        super().__init__()
        self.stride = pair(stride)
        self.pad = pair(pad)
        self.columns = None

    def forward(self, x, W, b):
        xp = cuda.get_array_module(x)

        from hytorch.backends.cuda.runtime import (
            selected, conv2d as native_conv, current_config, capturing_step,
        )
        mode = selected("conv", x, W, b)
        from hytorch.backends.cuda.runtime import _counts
        _counts['path_conv_' + (mode or 'default')] += 1
        if mode is not None:
            config = current_config()
            if (config.get("training_kernels") and mode == "im2col" and Config.enable_backprop
                    and capturing_step.get() and config["dweight"] == "packed"):
                y, self.columns = native_conv(x, W, b, self.stride, self.pad, variant=mode,
                                              tile=config["tile"], keep_columns=True)
                return y
            return native_conv(x, W, b, self.stride, self.pad,
                               variant=mode, tile=config["tile"])

        if xp is np:
            return conv2d_cpu_im2col_gemm_array(x, W, b, self.stride, self.pad)

        return conv2d_cpu_tensordot_array(x, W, b, self.stride, self.pad, xp=xp)

    def backward(self, gy):
        x, W, b = self.inputs
        # ==== gx ====
        gx = None
        if x.requires_grad:
            gx = deconv2d(gy, W, b=None, stride=self.stride, pad=self.pad,
                          outsize=(x.shape[2], x.shape[3]))
        # ==== gW ====
        gW = Conv2DGradW(self, self.columns)(x, gy)
        # ==== gb ====
        gb = None
        if b.data is not None:
            gb = gy.sum(axis=(0, 2, 3))
        return gx, gW, gb


def conv2d(x, W, b=None, stride=1, pad=0):
    return Conv2d(stride, pad)(x, W, b)


class Deconv2d(Function):
    def __init__(self, stride=1, pad=0, outsize=None):
        super().__init__()
        self.stride = pair(stride)
        self.pad = pair(pad)
        self.outsize = outsize

    def forward(self, x, W, b):
        xp = cuda.get_array_module(x)

        Weight = W
        SH, SW = self.stride
        PH, PW = self.pad
        C, OC, KH, KW = Weight.shape
        N, C, H, W = x.shape
        if self.outsize is None:
            out_h = get_deconv_outsize(H, KH, SH, PH)
            out_w = get_deconv_outsize(W, KW, SW, PW)
        else:
            out_h, out_w = pair(self.outsize)
        img_shape = (N, OC, out_h, out_w)

        from hytorch.backends.cuda.runtime import current_config, deconv_columns, selected
        native = xp is not np and current_config().get("training_kernels") and selected("conv", x, Weight)
        if native:
            gcol = deconv_columns(x, Weight)
        else:
            gcol = xp.tensordot(Weight, x, (0, 1))
        gcol = xp.rollaxis(gcol, 3)
        if native and (KH,KW,SH,SW,PH,PW) == (1,1,1,1,0,0) and (out_h,out_w) == (H,W):
            from hytorch.backends.cuda.full_native import pack
            y = pack(gcol[:,:,0,0])
        else:
            y = col2im_array(gcol, img_shape, (KH, KW), self.stride, self.pad,
                             to_matrix=False)
        # b, k, h, w
        if b is not None:
            self.no_bias = True
            y += b.reshape((1, b.size, 1, 1))
        return y

    def backward(self, gy):
        x, W, b = self.inputs

        # ==== gx ====
        gx = conv2d(gy, W, b=None, stride=self.stride, pad=self.pad)
        # ==== gW ====
        f = Conv2DGradW(self)
        gW = f(gy, x)
        # ==== gb ====
        gb = None
        if b.data is not None:
            gb = gy.sum(axis=(0, 2, 3))
        return gx, gW, gb


def deconv2d(x, W, b=None, stride=1, pad=0, outsize=None):
    return Deconv2d(stride, pad, outsize)(x, W, b)


class Conv2DGradW(Function):
    def __init__(self, conv2d, columns=None):
        self.columns = columns
        W = conv2d.inputs[1]
        kh, kw = W.shape[2:]
        self.kernel_size = (kh, kw)
        self.stride = conv2d.stride
        self.pad = conv2d.pad

    def forward(self, x, gy):
        xp = cuda.get_array_module(x)

        if xp is np:
            kh, kw = self.kernel_size
            col = im2col_array(x, self.kernel_size, self.stride, self.pad,
                               to_matrix=True)
            gy_matrix = gy.transpose(0, 2, 3, 1).reshape(-1, gy.shape[1])
            gW_matrix = cpu_gemm(gy_matrix.transpose(1, 0), col)
            return gW_matrix.reshape(gy.shape[1], x.shape[1], kh, kw)

        from hytorch.backends.cuda.runtime import capturing_step, selected, packed_dweight, _counts
        mode = selected("dweight", x, gy)
        _counts['path_dweight_' + (mode or 'cupy')] += 1
        if mode == "packed":
            try:
                return packed_dweight(x, gy, self.kernel_size, self.stride, self.pad, self.columns)
            except NotImplementedError as exc:
                if capturing_step.get():
                    raise
                from hytorch.backends.cuda import full_native
                full_native.fallback("Conv2DGradW",str(exc))
                _counts["dweight_fallback"] += 1
        col = im2col_array(x, self.kernel_size, self.stride, self.pad,
                           to_matrix=False)
        gW = xp.tensordot(gy, col, ((0, 2, 3), (0, 4, 5)))
        return gW

    def backward(self, gys):
        x, gy = self.inputs
        gW = gys  # Incoming cotangent, not the weak reference to our output.

        xh, xw = x.shape[2:]
        gx = None
        if x.requires_grad:
            gx = deconv2d(gy, gW, stride=self.stride, pad=self.pad,
                          outsize=(xh, xw))
        ggy = conv2d(x, gW, stride=self.stride, pad=self.pad)
        return gx, ggy


# =============================================================================
#  pooling(max-pooling) / average_pooling
# =============================================================================
class Pooling(Function):
    def __init__(self, kernel_size, stride=1, pad=0):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.pad = pad

    def forward(self, x):
        from hytorch.backends.cuda.runtime import selected, max_pool2d
        from hytorch.backends.cuda.runtime import _counts
        mode = selected("pool", x)
        _counts['path_pool_' + (mode or 'default')] += 1
        if mode == "native":
            y, self.indexes = max_pool2d(x, self.kernel_size, self.stride, self.pad)
            return y
        col = im2col_array(x, self.kernel_size, self.stride, self.pad,
                           to_matrix=False)

        N, C, KH, KW, OH, OW = col.shape
        col = col.reshape(N, C, KH * KW, OH, OW)
        self.indexes = col.argmax(axis=2)
        y = col.max(axis=2)
        return y

    def backward(self, gy):
        return Pooling2DGrad(self)(gy)

def pooling(x, kernel_size, stride=1, pad=0):
    return Pooling(kernel_size, stride, pad)(x)

class Pooling2DGrad(Function):
    def __init__(self, mpool2d):
        self.mpool2d = mpool2d
        self.kernel_size = mpool2d.kernel_size
        self.stride = mpool2d.stride
        self.pad = mpool2d.pad
        self.input_shape = mpool2d.inputs[0].shape
        self.dtype = mpool2d.inputs[0].dtype
        self.indexes = mpool2d.indexes

    def forward(self, gy):
        xp = cuda.get_array_module(gy)

        N, C, OH, OW = gy.shape
        N, C, H, W = self.input_shape
        KH, KW = pair(self.kernel_size)

        gcol = xp.zeros((N * C * OH * OW * KH * KW), dtype=self.dtype)

        indexes = (self.indexes.ravel()
                   + xp.arange(0, self.indexes.size * KH * KW, KH * KW))

        gcol[indexes] = gy.ravel()
        gcol = gcol.reshape(N, C, OH, OW, KH, KW)
        gcol = xp.swapaxes(gcol, 2, 4)
        gcol = xp.swapaxes(gcol, 3, 5)

        gx = col2im_array(gcol, (N, C, H, W), self.kernel_size, self.stride,
                          self.pad, to_matrix=False)
        return gx

    def backward(self, ggx):
        f = Pooling2DWithIndexes(self.mpool2d)
        return f(ggx)


class Pooling2DWithIndexes(Function):
    def __init__(self, mpool2d):
        self.kernel_size = mpool2d.kernel_size
        self.stride = mpool2d.stride
        self.pad = mpool2d.pad
        self.input_shape = mpool2d.inputs[0].shape
        self.dtype = mpool2d.inputs[0].dtype
        self.indexes = mpool2d.indexes

    def forward(self, x):
        col = im2col_array(x, self.kernel_size, self.stride, self.pad,
                           to_matrix=False)
        N, C, KH, KW, OH, OW = col.shape
        col = col.reshape(N, C, KH * KW, OH, OW)
        col = col.transpose(0, 1, 3, 4, 2).reshape(-1, KH * KW)
        indexes = self.indexes.ravel()
        col = col[np.arange(len(indexes)), indexes]
        return col.reshape(N, C, OH, OW)


def pooling(x, kernel_size, stride=1, pad=0):
    return Pooling(kernel_size, stride, pad)(x)


class AveragePooling(Function):
    def __init__(self, kernel_size, stride=1, pad=0):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.pad = pad
        self.input_shape = None

    def forward(self, x):
        self.input_shape = x.shape
        col = im2col_array(x, self.kernel_size, self.stride, self.pad,
                           to_matrix=False)
        y = col.mean(axis=(2, 3))
        return y

    def backward(self, gy):
        # TODO(Koki): This is simple implementation
        N, C, OH, OW = gy.shape
        KH, KW = pair(self.kernel_size)
        gy /= gy.dtype.type(KW * KH)
        gcol = broadcast_to(gy.reshape(-1), (KH, KW, N * C * OH * OW))
        gcol = gcol.reshape(KH, KW, N, C, OH, OW).transpose(2, 3, 0, 1, 4, 5)
        gx = col2im(gcol, self.input_shape, self.kernel_size, self.stride,
                    self.pad, to_matrix=False)
        return gx


def average_pooling(x, kernel_size, stride=1, pad=0):
    return AveragePooling(kernel_size, stride, pad)(x)


# =============================================================================
#  im2col / col2im
# =============================================================================
class Im2col(Function):
    def __init__(self, kernel_size, stride, pad, to_matrix):
        super().__init__()
        self.input_shape = None
        self.kernel_size = kernel_size
        self.stride = stride
        self.pad = pad
        self.to_matrix = to_matrix

    def forward(self, x):
        self.input_shape = x.shape
        y = im2col_array(x, self.kernel_size, self.stride, self.pad,
                         self.to_matrix)
        return y

    def backward(self, gy):
        gx = col2im(gy, self.input_shape, self.kernel_size, self.stride,
                    self.pad, self.to_matrix)
        return gx


def im2col(x, kernel_size, stride=1, pad=0, to_matrix=True):
    """Extract patches from an image based on the filter.

    Args:
        x (`dezero.Variable` or `ndarray`): Input variable of shape
            `(N, C, H, W)`
        kernel_size (int or (int, int)): Size of kernel.
        stride (int or (int, int)): Stride of kernel.
        pad (int or (int, int)): Spatial padding width for input arrays.
        to_matrix (bool): If True the `col` will be reshaped to 2d array whose
            shape is `(N*OH*OW, C*KH*KW)`

    Returns:
        `dezero.Variable`: Output variable. If the `to_matrix` is False, the
            output shape is `(N, C, KH, KW, OH, OW)`, otherwise
            `(N*OH*OW, C*KH*KW)`.

    Notation:
    - `N` is the batch size.
    - `C` is the number of the input channels.
    - `H` and `W` are the height and width of the input image, respectively.
    - `KH` and `KW` are the height and width of the filters, respectively.
    - `SH` and `SW` are the strides of the filter.
    - `PH` and `PW` are the spatial padding sizes.
    - `OH` and `OW` are the height and width of the output, respectively.
    """
    y = Im2col(kernel_size, stride, pad, to_matrix)(x)
    return y


class Col2im(Function):
    def __init__(self, input_shape, kernel_size, stride, pad, to_matrix):
        super().__init__()
        self.input_shape = input_shape
        self.kernel_size = kernel_size
        self.stride = stride
        self.pad = pad
        self.to_matrix = to_matrix

    def forward(self, x):
        y = col2im_array(x, self.input_shape, self.kernel_size, self.stride,
                         self.pad, self.to_matrix)
        return y

    def backward(self, gy):
        gx = im2col(gy, self.kernel_size, self.stride, self.pad,
                    self.to_matrix)
        return gx


def col2im(x, input_shape, kernel_size, stride=1, pad=0, to_matrix=True):
    return Col2im(input_shape, kernel_size, stride, pad, to_matrix)(x)


# =============================================================================
#  numpy im2col
# =============================================================================
def im2col_array(img, kernel_size, stride, pad, to_matrix=True):
    N, C, H, W = img.shape
    KH, KW = pair(kernel_size)
    SH, SW = pair(stride)
    PH, PW = pair(pad)
    OH = get_conv_outsize(H, KH, SH, PH)
    OW = get_conv_outsize(W, KW, SW, PW)

    xp = cuda.get_array_module(img)
    if xp != np:
        col = _im2col_gpu(img, kernel_size, stride, pad)
    else:
        img = np.pad(img,
                     ((0, 0), (0, 0), (PH, PH + SH - 1), (PW, PW + SW - 1)),
                     mode='constant', constant_values=(0,))
        col = np.ndarray((N, C, KH, KW, OH, OW), dtype=img.dtype)

        for j in range(KH):
            j_lim = j + SH * OH
            for i in range(KW):
                i_lim = i + SW * OW
                col[:, :, j, i, :, :] = img[:, :, j:j_lim:SH, i:i_lim:SW]

    if to_matrix:
        col = col.transpose((0, 4, 5, 1, 2, 3)).reshape((N * OH * OW, -1))

    return col


def conv2d_cpu_tensordot_array(x, W, b, stride=1, pad=0, xp=np):
    """Legacy CPU/GPU conv path kept for benchmark/reference comparison."""
    KH, KW = W.shape[2:]
    col = im2col_array(x, (KH, KW), stride, pad, to_matrix=False)
    y = xp.tensordot(col, W, ((1, 2, 3), (1, 2, 3)))
    if b is not None:
        y += b
    y = xp.rollaxis(y, 3, 1)
    return y


def conv2d_cpu_im2col_gemm_array(x, W, b, stride=1, pad=0):
    """CPU conv path: im2col + GEMM.

    Convolution is rewritten as matrix multiplication by unfolding each sliding
    window to one row (im2col), then multiplying with reshaped weights.

    The GEMM call is centralized so we can replace only this backend with a
    faster kernel later. Packing is intentionally not required in this stage.
    """
    N, C, H, W_in = x.shape
    OC, C_w, KH, KW = W.shape
    if C != C_w:
        raise ValueError("input channels mismatch: x.shape={}, W.shape={}".format(x.shape, W.shape))

    SH, SW = pair(stride)
    PH, PW = pair(pad)
    OH = get_conv_outsize(H, KH, SH, PH)
    OW = get_conv_outsize(W_in, KW, SW, PW)

    col = im2col_array(x, (KH, KW), stride, pad, to_matrix=True)
    W_matrix = W.reshape(OC, -1).transpose(1, 0)
    y_matrix = cpu_gemm(col, W_matrix, bias=b)
    y = y_matrix.reshape(N, OH, OW, OC).transpose(0, 3, 1, 2)
    return y


def col2im_array(col, img_shape, kernel_size, stride, pad, to_matrix=True):
    N, C, H, W = img_shape
    KH, KW = pair(kernel_size)
    SH, SW = pair(stride)
    PH, PW = pair(pad)
    OH = get_conv_outsize(H, KH, SH, PH)
    OW = get_conv_outsize(W, KW, SW, PW)

    if to_matrix:
        col = col.reshape(N, OH, OW, C, KH, KW).transpose(0, 3, 4, 5, 1, 2)

    xp = cuda.get_array_module(col)
    if xp != np:
        from hytorch.backends.cuda.runtime import selected, col2im as native_col2im, _counts
        mode = selected("col2im", col)
        _counts['path_col2im_' + (mode or 'default')] += 1
        if mode == "native":
            try:
                return native_col2im(col, img_shape, (SH, SW), (PH, PW))
            except NotImplementedError as exc:
                from hytorch.backends.cuda import full_native
                full_native.fallback("Col2im",str(exc))
                _counts["col2im_fallback_unsupported"] += 1
        img = _col2im_gpu(col, SH, SW, PH, PW, H, W)
        return img
    else:
        img = np.zeros((N, C, H + 2 * PH + SH - 1, W + 2 * PW + SW - 1),
                       dtype=col.dtype)
        for j in range(KH):
            j_lim = j + SH * OH
            for i in range(KW):
                i_lim = i + SW * OW
                img[:, :, j:j_lim:SH, i:i_lim:SW] += col[:, :, j, i, :, :]
        return img[:, :, PH:H + PH, PW:W + PW]


def _im2col_gpu(img, kernel_size, stride, pad):
    """im2col function for GPU.
    This code is ported from Chainer:
    https://github.com/chainer/chainer/blob/v6.4.0/chainer/utils/conv.py
    """
    n, c, h, w = img.shape
    kh, kw = pair(kernel_size)
    sy, sx = pair(stride)
    ph, pw = pair(pad)
    out_h = get_conv_outsize(h, kh, sy, ph)
    out_w = get_conv_outsize(w, kw, sx, pw)
    dy, dx = 1, 1
    col = cuda.cupy.empty((n, c, kh, kw, out_h, out_w), dtype=img.dtype)

    cuda.cupy.ElementwiseKernel(
        'raw T img, int32 h, int32 w, int32 out_h, int32 out_w,'
        'int32 kh, int32 kw, int32 sy, int32 sx, int32 ph, int32 pw,'
        'int32 dy, int32 dx',
        'T col',
        '''
           int c0 = i / (kh * kw * out_h * out_w);
           int ky = i / (kw * out_h * out_w) % kh;
           int kx = i / (out_h * out_w) % kw;
           int out_y = i / out_w % out_h;
           int out_x = i % out_w;
           int in_y = ky * dy + out_y * sy - ph;
           int in_x = kx * dx + out_x * sx - pw;
           if (in_y >= 0 && in_y < h && in_x >= 0 && in_x < w) {
             col = img[in_x + w * (in_y + h * c0)];
           } else {
             col = 0;
           }
        ''',
        'im2col')(img.reduced_view(),
                  h, w, out_h, out_w, kh, kw, sy, sx, ph, pw, dy, dx, col)

    return col


def _col2im_gpu(col, sy, sx, ph, pw, h, w):
    """col2im function for GPU.
    This code is ported from Chainer:
    https://github.com/chainer/chainer/blob/v6.4.0/chainer/utils/conv.py
    """
    n, c, kh, kw, out_h, out_w = col.shape
    dx, dy = 1, 1
    img = cuda.cupy.empty((n, c, h, w), dtype=col.dtype)

    cuda.cupy.ElementwiseKernel(
        'raw T col, int32 h, int32 w, int32 out_h, int32 out_w,'
        'int32 kh, int32 kw, int32 sy, int32 sx, int32 ph, int32 pw,'
        'int32 dx, int32 dy',
        'T img',
        '''
           int c0 = i / (h * w);
           int y  = i / w % h;
           int x  = i % w;
           T val = 0;
           for (int ky = 0; ky < kh; ++ky) {
             int out_y = (y + ph - ky * dy);
             if (0 > out_y || out_y >= out_h * sy) continue;
             if (out_y % sy != 0) continue;
             out_y /= sy;
             for (int kx = 0; kx < kw; ++kx) {
               int out_x = (x + pw - kx * dx);
               if (0 > out_x || out_x >= out_w * sx) continue;
               if (out_x % sx != 0) continue;
               out_x /= sx;
               int k = out_y + out_h * (kx + kw * (ky + kh * c0));
               val = val + col[out_x + out_w * k];
             }
           }
           img = val;
        ''',
        'col2im')(col.reduced_view(),
                  h, w, out_h, out_w, kh, kw, sy, sx, ph, pw, dx, dy, img)
    return img


# =========================================================
# Batch Normalization (for Conv2d feature maps)
# =========================================================


class BatchNorm(Function):
    def __init__(self, mean, var, eps=1e-5):
        self.mean = mean
        self.var = var
        self.eps = eps
        self.std = None

    def forward(self, x):
        xp = cuda.get_array_module(x)
        mean = xp.asarray(self.mean)
        var = xp.asarray(self.var)
        self.std = xp.sqrt(var + self.eps)         # ndarray
        y = (x - mean) / self.std
        return y                                    # ndarray

    def backward(self, gy):
        # ---- 全部用 Variable 运算，且对 (N,H,W) 维聚合 ----
        x = self.inputs[0]                         # Variable
        axes = (0, 2, 3)                            # sum over N,H,W，保留C
        N_HW = x.shape[0] * x.shape[2] * x.shape[3] # 标量

        # 把前向保存的均值/标准差包成常量 Variable（与 x 同设备）
        xp = cuda.get_array_module(x.data)
        mean = as_variable(xp.asarray(self.mean))  # shape=(1,C,1,1)
        std = as_variable(xp.asarray(self.std))   # shape=(1,C,1,1)

        x_mu = x - mean
        std_inv = 1.0 / std

        # 关键：用 hytorch.functions.sum，对 Variable 求和
        sum_gy = sum(gy, axis=axes, keepdims=True)
        sum_gy_xmu = sum(gy * x_mu, axis=axes, keepdims=True)

        # BN conv 版的梯度公式（Variable 版）
        gx = (1.0 / N_HW) * std_inv * (
                N_HW * gy
              - sum_gy
              - x_mu * (std_inv ** 2) * sum_gy_xmu
        )
        return gx


def batch_norm(x, gamma, beta, running_mean, running_var, eps=1e-5, momentum=0.9):
    xp = cuda.get_array_module(x.data)

    if Config.train:
        mean = x.data.mean(axis=(0, 2, 3), keepdims=True)  # 与 x 同设备
        var = x.data.var(axis=(0, 2, 3), keepdims=True)  # 与 x 同设备

        # 原地更新滑动均值方差（与 x 同设备，且与 running_mean/var 同设备）
        running_mean[...] = momentum * running_mean + (1 - momentum) * mean
        running_var[...] = momentum * running_var + (1 - momentum) * var
    else:
        mean = running_mean
        var = running_var

    y = BatchNorm(mean, var, eps)(x)  # -> Variable
    return gamma * y + beta  # 线性变换

