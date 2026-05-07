#define CURVE_ID BLS12_381

// #include <torch/extension.h>
// #include <cuda.h>
// #include <cuda_runtime.h>

#include <stdio.h>
#include <cmath>
#include "../../BatchZK/depends/libstl-cuda/vector.cuh"
#include "../../BatchZK/depends/libstl-cuda/algorithm.cuh"
#include <cooperative_groups.h>
#include "../../BatchZK/modules/sumcheck/primitives/field.cuh"
#include "../../BatchZK/modules/sumcheck/primitives/projective.cuh"
#include "../../BatchZK/modules/sumcheck/curves/curve_config.cuh"
#include "../../BatchZK/modules/sumcheck/test_vecs_381.cuh"
using namespace cooperative_groups;
using namespace libff;



/* 初始化函数 */
template<typename FieldT> 
__global__ void init_FieldT(FieldT *data, uint32_t num){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    // data[tid] = FieldT::zero();
    data[tid] = FieldT::from(num);
}


/* 测试函数 */
template<typename FieldT> 
__global__ void test0(FieldT *data){
    printf("--------------------------\n");
    printf("%lu\n", data[0]);
    // printf("%lu\n", data[1]);
    // printf("%lu\n", data[0] + data[1]);
}

template<typename FieldT> 
__global__ void test0_0(FieldT *data){
    printf("--------------------------\n");
    printf("%lu\n", data[0]);
    printf("%lu\n", data[1]);
    printf("%lu\n", data[2]);
    printf("%lu\n", data[3]);
    printf("%lu\n", data[4]);
    printf("%lu\n", data[5]);
    printf("%lu\n", data[6]);
    printf("%lu\n", data[7]);
    printf("%lu\n", data[8]);
    // printf("%lu\n", data[3]);
}


template<typename FieldT> 
__global__ void test1(libstl::vector<FieldT>* data){
    printf("--------------------------\n");
    printf("%lu\n", (*data)[0]);
    printf("%lu\n", (*data)[1]);
    printf("%lu\n", (*data)[2]);
    printf("%lu\n", (*data)[3]);

    printf("%lu\n", FieldT::zero()-FieldT::from(4));
    printf("%lu\n", FieldT::from(8));
    // printf("%lu\n", (*data)[0] + (*data)[2]);
    // printf("%lu\n", (*data)[19]);
    // printf("%lu\n", (*data)[20]);
    // printf("%lu\n", (*data)[3] + (*data)[3] - (*data)[2]);
}

template<typename FieldT> 
__global__ void test1_1(libstl::vector<FieldT>* data){
    printf("--------------------------\n");
    printf("%lu\n", (*data)[2048]);
    printf("%lu\n", (*data)[2049]);
}

template<typename FieldT> 
__global__ void test2(libstl::vector<FieldT>* data1, libstl::vector<FieldT>* data2){
    printf("--------------------------\n");
    size_t idx = (1 << 20)-3;
    printf("%lu\n", (*data1)[idx]);
    printf("%lu\n", (*data2)[idx]);
}


template<typename FieldT> 
__global__ void test3(libstl::vector<FieldT>* data1, libstl::vector<FieldT>* data2){
    printf("--------------------------\n");
    printf("%lu\n", (*data1)[0] + (*data2)[0]);
}

template<typename FieldT> 
__global__ void test4(libstl::vector<FieldT>* data1, libstl::vector<FieldT>* data2){
    printf("--------------------------\n");
    printf("%lu\n", (*data1)[0]);
    printf("%lu\n", (*data2)[0]);
    printf("%lu\n", (*data1)[0] * (*data2)[0]);
}


template<typename FieldT> 
__global__ void test5(libstl::vector<FieldT>* data){
    printf("--------------------------\n");
    printf("%lu\n", (*data)[2]);
    printf("%lu\n", (*data)[3]);
    printf("%lu\n", (*data)[4]);
    printf("%lu\n", (*data)[5]);
    printf("%lu\n", (*data)[8]);
    printf("%lu\n", (*data)[9]);

}

template<typename FieldT> 
__global__ void test6(libstl::vector<FieldT>* data, size_t start, size_t total_num){
    printf("--------------------------\n");
    for(int i=0;i<total_num;i++){
        printf("%lu\n", (*data)[i + start]);
    }


}


/* 创建函数 */
template<typename FieldT> 
__global__ void create_V(libstl::vector<FieldT>* V){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    (*V)[tid] = FieldT::from(tid);
}

template<typename FieldT> 
__global__ void create_max_pooling_data(libstl::vector<FieldT>* data, size_t n, size_t total_num){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < total_num){
        (*data)[idx] = FieldT::from(idx % n);
    }
}


#include "gkr_verifier/gkr_verifier.cuh"
#include "gkr_prover/gkr_prover.cuh"


template<typename FieldT> 
void gkr_protocol(gkr_prover<FieldT> p, gkr_verifier<FieldT> v, libstl::vector<FieldT> data, size_t logn){
    p.read_data(data);
    // test1<<<1,1>>>(data.gv);
    // for(size_t i=0;i<logn;i++){
    for(size_t i=0;i<logn;i++){
        v.set_uv_idx();
        // phase one
        p.init_phase_one(i);
        for(size_t k=0;k<i+1;k++){  // sumcheck
        // for(size_t k=0;k<1;k++){  // sumcheck
            FieldT *one_u = v.gen_random_u();
            FieldT *res = p.cal_poly_phase_one(one_u, i, k);
            v.check_u(res, i, k);
            // test0_0<<<1,1>>>(res);
        }
        // phase two
        p.init_phase_two(i);
        for(size_t k=0;k<i+1;k++){
        // for(size_t k=0;k<1;k++){
            FieldT *one_v = v.gen_random_v();
            FieldT *res = p.cal_poly_phase_two(one_v, i, k);
            v.check_v(res, i, k);
        }

        FieldT *alpha_beta = v.gen_alpha_beta();
        // test0<<<1,1>>>(alpha_beta);
        p.cal_alpha_beta(alpha_beta, i);
        v.set_next_H(p.V_u, p.V_v);
        // test0_0<<<1,1>>>(v.H);

    }

    v.final_check(data);

}



int main(){
    int device_id = 1;
    cudaDeviceProp prop;
    cudaError_t error = cudaGetDeviceProperties(&prop, device_id);
    error = cudaSetDevice(device_id);

    size_t bsz = 1 << 15;
    // size_t bsz = 51380224/2;
    size_t logn = 2;
    size_t n = 1 << logn;

    libstl::vector<scalar_t> data;
    new (&data) libstl::vector<scalar_t>(bsz * n);
    size_t total_num = bsz * n;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    if(total_num % thread_num != 0){
        block_num += 1;
    }
    create_max_pooling_data<<<block_num, thread_num>>>(data.gv, n, total_num);
    // test1<<<1,1>>>(data.gv);

    cudaEvent_t     start, stop;
    float   elapsedTime;
    cudaEventCreate( &start );
    cudaEventCreate( &stop );
    cudaEventRecord(start, 0);

    int count = 2;
    for(int i=0;i<count;i++){
        gkr_prover<scalar_t> p(bsz, logn);
        gkr_verifier<scalar_t> v(bsz, logn);

        gkr_protocol(p, v, data, logn);

        // p.free();
        // v.free();
    }   


    cudaEventRecord(stop, 0);
    cudaEventSynchronize( stop );
    cudaEventElapsedTime( &elapsedTime,start, stop ) ;
    printf( "Time to generate:  %3.3f ms\n", elapsedTime/count );


    cudaDeviceReset();
}


/*  python api   */


template<typename FieldT> 
__global__ void gpu_read_maxpooling_data(libstl::vector<FieldT>* data, int *src, size_t total_num, size_t n, int one_line, int stride){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t inner_idx = idx % n;
    size_t out_idx = idx / n;

    size_t inner_stride = stride;
    size_t out_stride = one_line / stride;

    size_t out_x = out_idx / out_stride;
    size_t out_y = out_idx % out_stride;
    size_t inner_x = inner_idx / inner_stride;
    size_t inner_y = inner_idx % inner_stride;

    size_t x = out_x * inner_stride + inner_x;
    size_t y = out_y * inner_stride + inner_y;

    size_t src_idx = x * one_line + y;

    int tmp = src[src_idx];
    if(tmp < 0){
        (*data)[idx] = FieldT::zero() - FieldT::from(-tmp);
        // printf("1111\n");
    }else{
        (*data)[idx] = FieldT::from(tmp);
    }

}

// int zk_maxpooling_gkr_prove(
//     torch::Tensor x,
//     int lognn,
//     int batchsize,
//     int one_line,
//     int stride, 
//     int device
// ){
//     TORCH_CHECK(x.is_cuda(), "Tensor x must be a CUDA tensor");

//     cudaDeviceProp prop;
//     cudaError_t error = cudaGetDeviceProperties(&prop, device);
//     error = cudaSetDevice(device);


//     size_t bsz = (size_t)batchsize;
//     size_t logn = (size_t)lognn;
//     size_t n = 1 << logn;

//     libstl::vector<scalar_t> data;
//     new (&data) libstl::vector<scalar_t>(bsz * n);
//     size_t total_num = bsz * n;
//     size_t thread_num = 32;
//     size_t block_num = total_num / thread_num;
//     if(total_num % thread_num != 0){
//         block_num += 1;
//     }
//     // create_max_pooling_data<<<block_num, thread_num>>>(data.gv, n, total_num);
//     // test1<<<1,1>>>(data.gv);
//     // printf("total_num=%d\n", (int)total_num);
//     // printf("n=%d\n", (int)n);
//     // printf("one_line=%d\n", (int)one_line);
//     // printf("stride=%d\n", (int)stride);
//     gpu_read_maxpooling_data<<<block_num, thread_num>>>(data.gv, x.data_ptr<int>(), total_num, n, one_line, stride);

//     gkr_prover<scalar_t> p(bsz, logn);
//     gkr_verifier<scalar_t> v(bsz, logn);

//     gkr_protocol(p, v, data, logn);

//     p.free();
//     v.free();
//     data.free();

//     return 1;
// }


