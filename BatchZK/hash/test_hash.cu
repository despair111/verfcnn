#include "../fields/bigint.cuh"
#include "../fields/fp_e.cuh"
#include <curand_precalc.h>
#include <stdio.h>
#include <cub/cub.cuh>
#include "hash.cuh"

using namespace libff;

__global__ void init_params() {
    gmp_init_allocator_();
    fp_e_init();
}


template<typename FieldT>
__global__ void hash_init(FieldT* in){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t tnum = blockDim.x * gridDim.x;
    in[tid] = FieldT(tid);
}

template<typename FieldT>
__global__ void hash_test(FieldT* in, sha256_digest_t* out){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    hash_sha256_digest(&in[2*tid], &in[2*tid + 1], &out[tid]);
}

template<typename FieldT>
__global__ void test1(FieldT* in){
    FieldT a = FieldT(0);
    FieldT b = FieldT(1);
    FieldT res1 = FieldT(0);
    FieldT res2 = FieldT(1);
    hash_sha256_digest(&a, &b, &res1);
    hash_sha256_digest(&b, &a, &res2);
    printf("%lu\n",res1.as_ulong());
    printf("%lu\n",res2.as_ulong());

}


int main()
{
    size_t init_size = 1024 * 1024 * 1024;
    void* mem;
    printf("main begin\n");
    if( cudaMalloc( (void**)&mem, init_size ) != cudaSuccess) printf("device malloc error!\n");
    libstl::initAllocator(mem, init_size);

    init_params<<<1, 1>>>();
    printf("init ok\n");

    int  num_items = 1<<25;
    Fp_e_model* d_in;
    sha256_digest_t* d_out;
    
    if( cudaMalloc( (void**)&d_in, 2 * num_items * sizeof(Fp_e_model) ) != cudaSuccess) printf("device malloc error!\n");
    if( cudaMalloc( (void**)&d_out,  num_items * sizeof(sha256_digest_t) ) != cudaSuccess) printf("device malloc error!\n");
    size_t thread_num = 32;
    size_t block_num = num_items / thread_num;
    hash_init<<<2 * block_num, thread_num>>>(d_in);

    test1<<<1,1>>>(d_in);

    cudaEvent_t     start, stop;
    float time = 0.0;
    cudaEventCreate( &start ) ;
    cudaEventCreate( &stop ) ;
    cudaEventRecord(start, 0);

    hash_test<<<block_num,thread_num>>>(d_in, d_out);

    cudaEventRecord(stop, 0);
    cudaEventSynchronize( stop );
    float   elapsedTime;
    cudaEventElapsedTime( &elapsedTime,start, stop ) ;
    printf( "Time to hash:  %3.3f ms\n", elapsedTime );

    cudaDeviceReset();
}