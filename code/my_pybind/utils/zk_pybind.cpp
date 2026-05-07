#include <torch/extension.h>
#include <vector>

// CUDA函数声明
// int zk_multiconv_prove(
//     torch::Tensor x,
//     torch::Tensor w,
//     torch::Tensor y,
//     int nn,
//     int mm, 
//     int cc,
//     int dd,
//     int device
// );



// int zk_linear_prove(
//     torch::Tensor x,
//     torch::Tensor w,
//     torch::Tensor y,
//     int logmm, 
//     int logkk,
//     int lognn,
//     int device
// );


// int zk_maxpooling_gkr_prove(
//     torch::Tensor x,
//     int lognn,
//     int batchsize,
//     int one_line,
//     int stride, 
//     int device
// );

// int zk_relu_sumcheck_prove(
//     torch::Tensor x,
//     torch::Tensor y,
//     torch::Tensor z,
//     int lognn,
//     int device
// );

int zk_logup_prove(
    torch::Tensor x,
    torch::Tensor y,
    int lognn,
    int device
);


// Python绑定
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    // m.def("zk_multiconv_prove", &zk_multiconv_prove, "prove multiconv");
    // m.def("zk_linear_prove", &zk_linear_prove, "prove linear");
    // m.def("zk_maxpooling_gkr_prove", &zk_maxpooling_gkr_prove, "prove maxpooling gkr");
    // m.def("zk_relu_sumcheck_prove", &zk_relu_sumcheck_prove, "prove relu sumcheck");
    m.def("zk_logup_prove", &zk_logup_prove, "prove logup");
    
    // 可以添加文档字符串
    m.doc() = "gpu zk prove";
}