#include "../../fields/bigint.cuh"
#include "../../fields/fp_e.cuh"
#include <stdio.h>
#include <cmath>
#include "../../depends/libstl-cuda/vector.cuh"
#include "../../depends/libstl-cuda/algorithm.cuh"
#include <cooperative_groups.h>
using namespace cooperative_groups;

using namespace libff;

/* 初始化函数 */
__global__ void init_params() {
    gmp_init_allocator_();
    fp_e_init();
}

template<typename FieldT> 
__global__ void init_vector(libstl::vector<FieldT> *data){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    (*data)[tid] = FieldT(0);
}


__global__ void init_sizet(size_t *data){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    data[tid] = 0;
}

/* 创建数据 */
template<typename FieldT> 
__global__ void gpu_create_data(libstl::vector<FieldT> *data){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    (*data)[tid] = FieldT(tid);
}


/* 测试函数 */
__global__ void test0(){
    printf("---------------------------\n");
}


template<typename FieldT>
__global__ void test1(libstl::vector<FieldT> *data){
    printf("%lu\n", (*data)[0].as_ulong());
    printf("%lu\n", (*data)[1].as_ulong());
    printf("%lu\n", (*data)[2].as_ulong());
}

__global__ void test2(int *data){
    printf("%d\n", data[0]);
    printf("%d\n", data[1]);
    printf("%d\n", data[2]);

}

template<typename FieldT>
__global__ void test3(libstl::vector<FieldT> *data, size_t num){
    size_t count = 0;
    for(size_t i = 0;i<num;i++){
        if((*data)[i] != FieldT(0)){
            count ++ ;
        }
    }
    printf("%d\n", count);
    printf("%d\n", num);
}

template<typename FieldT>
__global__ void test4(libstl::vector<FieldT> *data, int *start1, int *start2 ,int count){
    int i = 0, j = 0;
    for(i=0;i<count;i++){
        printf("\n");
        for(j=0;j<5;j++){
            printf("%lu\n", (*data)[j + start1[i]].as_ulong());
        }
    }
    for(i=0;i<count;i++){
        printf("\n");
        for(j=0;j<5;j++){
            printf("%lu\n", (*data)[j + start2[i] + start1[count]].as_ulong());
        }
    }
}


#include "./linear_encode/linear_encode_matrix.cuh"


int main(){
    // init 
    size_t init_size = 1024 * 1024 * 1024;
    void* mem;
    if( cudaMalloc( (void**)&mem, 1*init_size ) != cudaSuccess) printf("device malloc error!\n");
    libstl::initAllocator(mem, 1*init_size);

    init_params<<<1,1>>>();

    // 数据初始化
    size_t n = 25;
    size_t total_num = 1 << n;
    size_t column = 128;
    size_t row = total_num / column;

    double target_distance = 0.07;
    size_t n0 = (size_t) (1.0 / target_distance) - 1;   // 阈值

    double alpha = 0.238, r = 1.72;   // 矩阵扩大和缩小的过程

    size_t cn = 10, dn = 20;    // At的degree 和 At+1的degree

    // 数据
    libstl::vector<Fp_e_model> data;
    libstl::vector<Fp_e_model> res;
    new (&data) libstl::vector<Fp_e_model>(row);
    size_t thread_num = 32;
    size_t block_num = row / 32;
    gpu_create_data<<<block_num, thread_num>>>(data.gv);

    // 定义矩阵
    linear_encode_matrix<Fp_e_model> mat(alpha, r, n0, cn, dn, row);   // 生成矩阵

    size_t count = 50;
    size_t i = 0;
    for(i=0;i<count;i++){
        test0<<<1,1>>>();
        cudaEvent_t     start, stop;
        cudaEventCreate( &start );
        cudaEventCreate( &stop );
        cudaEventRecord(start, 0);

        res = mat.encode(data);

        cudaEventRecord(stop, 0);
        cudaEventSynchronize( stop );
        float   elapsedTime;
        cudaEventElapsedTime( &elapsedTime,start, stop ) ;
        printf( "Time to generate:  %3.3f ms\n", elapsedTime );

       
    }
    cudaDeviceReset();
}