#define CURVE_ID BLS12_381

// #include "../../fields/bigint.cuh"
// #include "../../fields/fp_e.cuh"
#include <stdio.h>
#include <cmath>
#include "../../depends/libstl-cuda/vector.cuh"
#include "../../depends/libstl-cuda/algorithm.cuh"
#include <cooperative_groups.h>
// #include "primitives/field.cuh"
// #include "primitives/projective.cuh"
#include "curves/curve_config.cuh"
#include "test_vecs_381.cuh"
using namespace cooperative_groups;

using namespace libff;


/* 初始化函数 */
// __global__ void init_params() {
//     gmp_init_allocator_();
//     fp_e_init();
// }

template<typename FieldT> 
__global__ void init_FieldT(FieldT *data){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    // data[tid] = FieldT(0);
    data[tid] = FieldT::zero();
}

template<typename FieldT> 
__global__ void init_vector(libstl::vector<FieldT> *data){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    //(*data)[tid] = FieldT(0);
    (*data)[tid] = FieldT::zero();
}

template<typename FieldT> 
__global__ void init_vector_1(libstl::vector<FieldT> *data){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    // (*data)[tid] = FieldT(1);
    (*data)[tid] = FieldT::one();
}

template<typename FieldT> 
__global__ void change_FieldT_pointer(FieldT **gpu_data, FieldT *data, size_t i){
    gpu_data[i] = data;
} 

/* 测试函数 */
__global__ void test0(){
    printf("--------------------------\n");
}

template<typename FieldT> 
__global__ void test1(libstl::vector<FieldT> *data){
    printf("%lu\n", (*data)[0].as_ulong());
    printf("%lu\n", (*data)[1].as_ulong());
    printf("%lu\n", (*data)[2].as_ulong());
    printf("%lu\n", (*data)[3].as_ulong());
}

template<typename FieldT> 
__global__ void test2(FieldT *data){
    printf("%lu\n", data[0].as_ulong());
    printf("%lu\n", data[1].as_ulong());
    printf("%lu\n", data[2].as_ulong());
    printf("%lu\n", data[3].as_ulong());
}

struct cpu_mem{
    unsigned char data[32];
};

#include "./other/item.cuh"
#include "./other/poly.cuh"
#include "./prover/sumcheck_prover.cuh"
#include "./verifier/sumcheck_verifier.cuh"

/* 创建数据 */
template<typename FieldT> 
__global__ void gpu_create_data(libstl::vector<FieldT> *data){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    (*data)[tid] = FieldT::one();
    //(*data)[tid] = FieldT(tid);
}

/* 乘法加法计算 */
template<typename FieldT> 
__global__ void cal_mul(libstl::vector<FieldT> *dst, libstl::vector<FieldT> *source){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    (*dst)[tid] = (*dst)[tid] * (*source)[tid];
}

template<typename FieldT> 
__global__ void cal_add(FieldT *dst, FieldT *source){
    dst[0] = dst[0] + source[0];
}


/* 计算H */
template<typename FieldT> 
void cal_H(Item<FieldT>* items, size_t item_num, FieldT *H){
    size_t i = 0;
    size_t j = 0;
    FieldT* mid_H; 
    cudaMalloc((void**)&mid_H, 1 * sizeof(Fp_e_model));
    init_FieldT<<<1, 1>>>(mid_H);

    for(i=0;i<item_num;i++){
        libstl::vector<FieldT> mul_temp(items[i].num);
        size_t thread_num = 32;
        size_t block_num = items[i].num / thread_num;
        init_vector_1<<<block_num, thread_num>>>(mul_temp.gv);
        for(j=0; j<items[i].exp; j++){
            cal_mul<<<block_num, thread_num>>>(mul_temp.gv, items[i].data[j].gv);
        }
        size_t sum_bytes;
        void* sum_storage = libstl::alg_sum(mid_H, mul_temp, sum_bytes);
        libstl::alg_sum(mid_H, mul_temp, sum_storage, sum_bytes);
        cal_add<<<1, 1>>>(H, mid_H);
    }

}


int main(){
    int device_id = 1;
    cudaDeviceProp prop;
    cudaError_t error = cudaGetDeviceProperties(&prop, device_id);
    error = cudaSetDevice(device_id);

    size_t n = 20;
    size_t i = 0;

    scalar_t *H;
    cudaMalloc((void**)&H, 1 * sizeof(scalar_t));
    init_FieldT<<<1,1>>>(H);

    size_t item_num = 1;  
    size_t exp[item_num] = {2};
    size_t max_exp = 2;

    // 生成数据
    libstl::vector<scalar_t> *data;
    size_t total_num = 1 << n;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;

    data = new libstl::vector<scalar_t>[max_exp];
    for(i=0;i<max_exp;i++){
        new (&data[i]) libstl::vector<scalar_t>(total_num);
        gpu_create_data<<<block_num, thread_num>>>(data[i].gv);
    }
    
    cudaStream_t stream_cal;
    cudaStream_t stream_host_to_dev;
    cudaStream_t stream_dev_to_host;
    cudaStreamCreate(&stream_cal);
    cudaStreamCreate(&stream_host_to_dev);
    cudaStreamCreate(&stream_dev_to_host);

    int stream_n = 1;
    cudaStream_t *stream_cal1;
    cudaStream_t *stream_host_to_dev1;
    cudaStream_t *stream_dev_to_host1;
    stream_cal1 = (cudaStream_t *)malloc(stream_n * sizeof(cudaStream_t));
    stream_host_to_dev1 = (cudaStream_t *)malloc(stream_n * sizeof(cudaStream_t));
    stream_dev_to_host1 = (cudaStream_t *)malloc(stream_n * sizeof(cudaStream_t));
    for(i=0;i<stream_n;i++){
        cudaStreamCreate(stream_cal1+i);
        cudaStreamCreate(stream_host_to_dev1+i);
        cudaStreamCreate(stream_dev_to_host1+i);
    }

    // 定义items
    Item<scalar_t> items[item_num];
    for(i=0;i<item_num;i++){
        new (&items[i]) Item<scalar_t>(exp[i], n);
        items[i].read_data(data);
    }
    // 求和
    cal_H(items, item_num, H);

    // 定义prover和verifier
    sumcheck_prover<scalar_t> p(item_num, exp, n, max_exp, stream_cal, stream_host_to_dev, stream_dev_to_host);
    sumcheck_verifier<scalar_t> v(n, max_exp);

    sumcheck_prover<scalar_t> *p1 = (sumcheck_prover<scalar_t> *)malloc(stream_n * sizeof(sumcheck_prover<scalar_t>));
    for(i=0;i<stream_n;i++){
        p1[i] = sumcheck_prover<scalar_t>(item_num, exp, n, max_exp, stream_cal1[i], stream_host_to_dev1[i], stream_dev_to_host1[i]);
    }
    
    size_t count = 10;
    for(i=0;i<count;i++){
        // test0<<<1,1>>>();

        v.read_data(H);
        scalar_t *rv = v.generate_random_value();

        for(int j=0;j<stream_n;j++){
            cudaStreamSynchronize(stream_cal1[j]);
            cudaStreamSynchronize(stream_dev_to_host1[j]);
            cudaStreamSynchronize(stream_host_to_dev1[j]);
        }
        for(int j=0;j<stream_n;j++){
            p1[j].read_data(items); 
        }

        cudaEvent_t     start, stop;
        cudaEventCreate( &start );
        cudaEventCreate( &stop );
        cudaEventRecord(start, 0);

        for(int j=0;j<stream_n;j++){
            p1[j].cal_poly(rv);
        }
        
        cudaEventRecord(stop, 0);
        cudaEventSynchronize( stop );
        float   elapsedTime;
        cudaEventElapsedTime( &elapsedTime,start, stop ) ;
        printf( "Time to generate:  %3.3f ms\n", elapsedTime );

        cudaStreamSynchronize( stream_cal );
        cudaStreamSynchronize( stream_dev_to_host );
        cudaStreamSynchronize( stream_host_to_dev );
    }
    cudaDeviceReset();
}