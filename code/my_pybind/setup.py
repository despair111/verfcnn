# from setuptools import setup, find_packages
# from torch.utils.cpp_extension import BuildExtension, CUDAExtension
# import os

# # 获取当前目录
# current_dir = os.path.dirname(os.path.abspath(__file__))

# # 设置相关路径
# BASE_DIR = "/data2/cyx/verfcnn/BatchZK"
# DEPENDS_DIR = os.path.join(BASE_DIR, "depends/libstl-cuda")
# COMMON_DIR = os.path.join(BASE_DIR, "common")
# MINI_MP_DIR = os.path.join(BASE_DIR, "mini-mp-cuda")

# setup(
#     name='zk_prove',
#     version='0.1.0',
#     description='Ours GPU ZK Prove',
    
#     packages=find_packages(),
    
#     # # 多个扩展模块
#     # ext_modules=[
#     #     # 1. 首先创建共享库（包含公共文件）
#     #     CUDAExtension(
#     #         name='batchzk_shared',  # 共享库
#     #         sources=[
#     #             # 公共CUDA文件
#     #             os.path.join(DEPENDS_DIR, 'memory.cu'),
#     #             os.path.join(COMMON_DIR, 'utils.cu'),
#     #             os.path.join(MINI_MP_DIR, 'mini-mp-cuda.cu'),
#     #         ],
#     #         include_dirs=[
#     #             current_dir,
#     #             BASE_DIR,
#     #             DEPENDS_DIR,
#     #             COMMON_DIR,
#     #             MINI_MP_DIR,
#     #         ],
#     #         extra_compile_args={
#     #             'cxx': ['-O3', '-std=c++17', '-fPIC'],
#     #             'nvcc': [
#     #                 '-O3',
#     #                 '--use_fast_math',
#     #                 '-arch=sm_80',
#     #                 '-rdc=true',
#     #                 '--expt-extended-lambda',
#     #                 '-Xcompiler', '-fPIC',
#     #                 '-Xcompiler', '-Wall',
#     #                 '-std=c++17',
#     #                 # 编译为共享库
#     #                 '--compiler-options', '-fPIC',
#     #             ]
#     #         },

#     #     ),
        

#     #     CUDAExtension(
#     #         name='MultiConv',
#     #         sources=[
#     #             '/data2/cyx/verfcnn/code/zk_MultiConv/zk_MultiConv.cu',
#     #             'utils/zk_pybind.cpp'
#     #         ],
#     #         include_dirs=[
#     #             current_dir,
#     #             BASE_DIR,
#     #             DEPENDS_DIR,
#     #             COMMON_DIR,
#     #             MINI_MP_DIR,
#     #         ],
#     #         extra_compile_args={
#     #             'cxx': ['-O3', '-std=c++17', '-fPIC'],
#     #             'nvcc': [
#     #                 '-O3',
#     #                 '--use_fast_math',
#     #                 '-arch=sm_80',
#     #                 '-rdc=true',
#     #                 '--expt-extended-lambda',
#     #                 '-Xcompiler', '-fPIC',
#     #                 '-Xcompiler', '-Wall',
#     #                 '-std=c++17',
#     #                 # 链接时使用共享代码
#     #                 '-dlink',  # 设备链接
#     #             ]
#     #         },
#     #         # 链接到共享库（假设生成了libbatchzk_shared.a）
#     #         extra_link_args=[
#     #             '-L.',
#     #             '-lbatchzk_shared',
#     #             # '-rdc=true',
#     #         ],
#     #     ),
        
#     # ],

#     ext_modules=[
#         # 1. 主扩展（包含所有公共文件）
#         CUDAExtension(
#             name='zk_prove', 
#             sources=[
#                 # C++包装器
#                 '/data2/cyx/verfcnn/code/my_pybind/utils/zk_pybind.cpp',
                
#                 # 主CUDA文件
#                 '/data2/cyx/verfcnn/code/zk_MultiConv/zk_MultiConv.cu',
                
#                 # 公共依赖文件（直接包含）
#                 '/data2/cyx/verfcnn/BatchZK/depends/libstl-cuda/memory.cu',
#                 '/data2/cyx/verfcnn/BatchZK/common/utils.cu',
#                 '/data2/cyx/verfcnn/BatchZK/mini-mp-cuda/mini-mp-cuda.cu',
#             ],
#             include_dirs=[
#                 '/data2/cyx/verfcnn/code/my_pybind',
#                 '/data2/cyx/verfcnn/BatchZK',
#                 '/data2/cyx/verfcnn/BatchZK/depends/libstl-cuda',
#                 '/data2/cyx/verfcnn/BatchZK/common',
#                 '/data2/cyx/verfcnn/BatchZK/mini-mp-cuda',
#             ],
#             extra_compile_args={
#                 'cxx': ['-O3', '-std=c++17', '-fPIC', '-Wall'],
#                 'nvcc': [
#                     '-O3',
#                     '--use_fast_math',
#                     '-arch=sm_80',
#                     '-rdc=true',          # ✅ 正确位置：编译标志
#                     '--expt-extended-lambda',
#                     '-Xcompiler', '-fPIC',
#                     '-Xcompiler', '-Wall',
#                     '-std=c++17',
#                     # ✅ 重要：添加设备链接标志
#                     '-dlink',              # 设备链接
#                     # 或使用完整的设备链接
#                     '--relocatable-device-code=true',
#                 ]
#             },
#             extra_link_args=[
#                 # 对于RDC，需要链接设备运行时库
#                 '-lcudadevrt',
#                 # '-rdc=true',  # 链接时也需要
#             ],
#             libraries=['cudart', 'cudadevrt'],
#         ),
#     ],
    
#     install_requires=[
#         'torch>=1.9.0',
#     ],
    
#     cmdclass={
#         'build_ext': BuildExtension
#     },
    
#     python_requires='>=3.7',
# )



from setuptools import setup, find_packages
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
import os

# 获取当前目录
current_dir = os.path.dirname(os.path.abspath(__file__))

# 定义外部依赖文件路径
depends_path = "/data2/cyx/verfcnn/BatchZK/depends/libstl-cuda"
common_path = "/data2/cyx/verfcnn/BatchZK/common"
mini_mp_path = "/data2/cyx/verfcnn/BatchZK/mini-mp-cuda"
utils_path = "/data2/cyx/verfcnn/code/my_pybind/utils"
multiconv_path = "/data2/cyx/verfcnn/code/zk_MultiConv"
linear_path = "/data2/cyx/verfcnn/code/matmul"
application_path = "/data2/cyx/verfcnn/code/application"
gkr_path = '/data2/cyx/verfcnn/code/gkr'
sumcheck_path = '/data2/cyx/verfcnn/code/sumcheck'
logup_path = '/data2/cyx/verfcnn/code/logup'

setup(
    name='zk_prove',
    version='0.1.0',
    description='PyTorch CUDA Extension Example',
    
    packages=find_packages(),
    
    ext_modules=[
        CUDAExtension(
            name='zk_prove',
            sources=[
                f'{utils_path}/zk_pybind.cpp',

                # f'{multiconv_path}/zk_MultiConv.cu',
                # f'{linear_path}/matmul.cu',
                # f'{gkr_path}/gkr.cu',
                # f'{sumcheck_path}/twisted_evalution.cu',
                f'{logup_path}/logup.cu',

                # f'{application_path}/all_api.cu',

                f'{depends_path}/memory.cu',
                f'{common_path}/utils.cu',
                f'{mini_mp_path}/mini-mp-cuda.cu'
            ],
            include_dirs=[
                current_dir,
                depends_path,
                common_path,
                mini_mp_path,
                utils_path,
                multiconv_path,
                linear_path,
                application_path,
                gkr_path,
                sumcheck_path,
                logup_path,
                os.path.join(depends_path, 'include'),
                os.path.join(depends_path, '../include'),  # 可能还有其他包含目录
            ],
            extra_compile_args={
                'cxx': ['-O3', '-std=c++17', '-fPIC'],
                'nvcc': [
                    '-O3',
                    '-arch=sm_80',
                    '-std=c++17',
                    '--expt-extended-lambda',
                    '-rdc=true',               # 启用可重定位设备代码
                    '--expt-relaxed-constexpr',
                    '-Xcompiler', '-fPIC',     # 传递-fPIC给编译器
                    '--generate-line-info',    # 可选：生成调试信息
                    '--relocatable-device-code=true',  # 另一种写法
                    '-D_FORCE_INLINES',       # 强制内联
                ]
            },
            # 使用library_dirs和libraries替代extra_link_args
            library_dirs=[
                '/usr/local/cuda/lib64',      # CUDA库路径
            ],
            libraries=[
                'cudart',
                'cudadevrt',                  # CUDA设备运行时库
            ],
            # 添加额外的链接器标志
            extra_link_args=[
                # 传递特定于nvcc的链接选项给链接器
                '-Wl,--no-as-needed',         # 强制链接所有库
            ],
            # 告诉PyTorch这是一个RDC编译
            dlink=True,                       # 启用设备代码链接
            dlink_libraries=[],               # 如果需要，可以添加其他设备库
        )
    ],
    
    install_requires=[
        'torch>=1.9.0',
    ],
    
    cmdclass={
        'build_ext': BuildExtension
    },
    
    python_requires='>=3.7',
    classifiers=[
        'Programming Language :: Python :: 3',
        'License :: OSI Approved :: MIT License',
        'Operating System :: POSIX :: Linux',
    ],
)