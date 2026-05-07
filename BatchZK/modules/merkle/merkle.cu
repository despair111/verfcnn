#include "../../fields/bigint.cuh"
#include "../../fields/fp_e.cuh"
#include <stdio.h>
#include <cmath>
#include "../../depends/libstl-cuda/vector.cuh"
#include "../../depends/libstl-cuda/algorithm.cuh"
#include <cooperative_groups.h>
#include "../../hash/hash.cuh"
using namespace cooperative_groups;

using namespace libff;


/* 测试函数 */
__global__ void test0(){
    printf("---------------------\n");

}

template<typename FieldT> 
__global__ void test1(libstl::vector<FieldT> *data){
    printf("%lu\n", (*data)[0].as_ulong());
    printf("%lu\n", (*data)[1].as_ulong());
    printf("%lu\n", (*data)[2].as_ulong());
    printf("%lu\n", (*data)[3].as_ulong());
}

#include "./tree/merkle_tree.cuh"

/* 初始化函数 */
__global__ void init_params() {
    gmp_init_allocator_();
    fp_e_init();
}

/* 创建数据 */
template<typename FieldT> 
__global__ void gpu_create_data(libstl::vector<FieldT> *data){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    (*data)[tid] = FieldT(tid);
}


int main(){
    int device_id = 1;
    cudaDeviceProp prop;
    cudaError_t error = cudaGetDeviceProperties(&prop, device_id);
    error = cudaSetDevice(device_id);
    // init 
    size_t init_size = 1024 * 1024 * 1024;
    void* mem;
    if( cudaMalloc( (void**)&mem, 1*init_size ) != cudaSuccess) printf("device malloc error!\n");
    libstl::initAllocator(mem, 1*init_size);

    init_params<<<1,1>>>();

    size_t n = 20;
    size_t total_num = 1 << n;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;

    // 创建数据
    libstl::vector<Fp_e_model> data;
    new (&data) libstl::vector<Fp_e_model>(total_num);
    gpu_create_data<<<block_num, thread_num>>>(data.gv);

    // 定义merkle_tree的实例
    merkle_tree<Fp_e_model> mt(n);

    size_t check_num = 10;
    size_t *idx = (size_t *)malloc(check_num * sizeof(size_t));
    size_t len = 1 << n;
    for(size_t j=0;j<check_num;j++){
        idx[j] = rand() % len;
    }

    size_t i = 0;
    size_t count = 10;
    for(i=0;i<count;i++){
        test0<<<1,1>>>();

        mt.read_data(data);
        cudaEvent_t     start, stop;
        cudaEventCreate( &start );
        cudaEventCreate( &stop );
        cudaEventRecord(start, 0);
        mt.create_tree();
        // mt.check_tree(check_num, idx);

        cudaEventRecord(stop, 0);
        cudaEventSynchronize( stop );
        float   elapsedTime;
        cudaEventElapsedTime( &elapsedTime,start, stop ) ;
        printf( "Time to generate:  %3.3f ms\n", elapsedTime );
    }
    cudaDeviceReset();
}
