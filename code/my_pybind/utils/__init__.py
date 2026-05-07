import torch
from torch.utils.cpp_extension import load

# 动态加载CUDA扩展
_zk_ops = load(
    name='cuda_ops',
    sources=[
        '/data2/cyx/verfcnn/code/my_pybind/utils/zk_pybind.cpp',

        # '/data2/cyx/verfcnn/code/zk_MultiConv/zk_MultiConv.cu',
        # '/data2/cyx/verfcnn/code/matmul/matmul.cu'
        # '/data2/cyx/verfcnn/code/gkr/gkr.cu',
        # '/data2/cyx/verfcnn/code/sumcheck/twisted_evalution.cu',
        '/data2/cyx/verfcnn/code/logup/logup.cu',

        # '/data2/cyx/verfcnn/code/application/all_api.cu'
    ],
    verbose=True
)


# def zk_multiconv_prove(x: torch.Tensor, w: torch.Tensor, y: torch.Tensor, nn: int, mm: int, cc: int, dd: int, device: int) -> int:
#     return _zk_ops.zk_multiconv_prove(x, w, y, nn, mm ,cc, dd, device)

# def zk_linear_prove(x: torch.Tensor, w: torch.Tensor, y: torch.Tensor, logmm: int, logkk: int, lognn: int, device: int) -> int:
#     return _zk_ops.zk_linear_prove(x, w, y, logmm, logkk, lognn, device)

# def zk_maxpooling_gkr_prove(x: torch.Tensor, lognn: int, batchsize: int, one_line: int, stride: int, device: int) -> int:
#     return _zk_ops.zk_maxpooling_gkr_prove(x, lognn, batchsize, one_line, stride, device)

# def zk_relu_sumcheck_prove(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, lognn: int, device: int) -> int:
#     return _zk_ops.zk_relu_sumcheck_prove(x, y, z, lognn, device)

def zk_logup_prove(x: torch.Tensor, y: torch.Tensor, lognn: int, device: int) -> int:
    return _zk_ops.zk_logup_prove(x, y, lognn, device)

# __all__ = ['zk_multiconv_prove']
# __all__ = ['zk_linear_prove']
# __all__ = ['zk_maxpooling_gkr_prove']
# __all__ = ['zk_relu_sumcheck_prove']
__all__ = ['zk_logup_prove']


# __all__ = ['zk_multiconv_prove','zk_linear_prove']




