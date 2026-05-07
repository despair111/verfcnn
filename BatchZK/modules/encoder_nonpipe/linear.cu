#include "../../fields/bigint.cuh"
#include "../../fields/fp_e.cuh"
#include <stdio.h>
#include <cmath>
#include "../../depends/libstl-cuda/vector.cuh"
#include "../../depends/libstl-cuda/algorithm.cuh"
#include <cooperative_groups.h>
using namespace cooperative_groups;

using namespace libff;

#include "./matrix/matrix.cuh"


__global__ void test0(){
    printf("--------------------\n");
}

/* 初始化函数 */
__global__ void init_params() {
    gmp_init_allocator_();
    fp_e_init();
}

template<typename FieldT>
__global__ void create_data(libstl::vector<FieldT>* data){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    (*data)[tid] = FieldT(tid);
}


int main(){
    // init 
    size_t init_size = 1024 * 1024 * 1024;
    void* mem;
    if( cudaMalloc( (void**)&mem, 1*init_size ) != cudaSuccess) printf("device malloc error!\n");
    libstl::initAllocator(mem, 1*init_size);

    init_params<<<1,1>>>();

    size_t lg_N = 25;
    size_t N = pow(2, lg_N);
    size_t column = 128;
    size_t row = N / column;

    double target_distance = 0.07;
    size_t n0 = (size_t) (1.0 / target_distance) - 1;   // 阈值
    double alpha = 0.238, r = 1.72;   // 
    size_t cn = 10, dn = 20;    // At的degree 和 At+1的degree

    matrix<Fp_e_model> mat(alpha, r, n0, cn, dn, row);   // 生成矩阵

    size_t total_num = row;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    libstl::vector<Fp_e_model> data = libstl::vector<Fp_e_model>(total_num);
    create_data<<<block_num, thread_num>>>(data.gv);

    int count = 50; 
    for(int i=0;i<count;i++){
        test0<<<1,1>>>();
        cudaEvent_t     start, stop;
        cudaEventCreate( &start );
        cudaEventCreate( &stop );
        cudaEventRecord(start, 0); 

        mat.encode_data(data);

        cudaEventRecord(stop, 0);
        cudaEventSynchronize( stop );
        float   elapsedTime;
        cudaEventElapsedTime( &elapsedTime,start, stop ) ;
        printf( "Time to generate:  %3.3f ms\n", elapsedTime );
    }
    cudaDeviceReset();
}