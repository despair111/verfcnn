#define CURVE_ID BLS12_381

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
    // printf("%lu\n", data[2]);
}


template<typename FieldT> 
__global__ void test1(libstl::vector<FieldT>* data){
    printf("--------------------------\n");
    printf("%lu\n", (*data)[0]);
    printf("%lu\n", (*data)[1]);
    printf("%lu\n", (*data)[2]);
    printf("%lu\n", (*data)[20]);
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

/* 创建函数 */
template<typename FieldT> 
__global__ void create_V(libstl::vector<FieldT>* V){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    (*V)[tid] = FieldT::from(tid);
}


#include "linear_encode/linear_encode.cuh" 


int main(){

    int device_id = 1;
    cudaDeviceProp prop;
    cudaError_t error = cudaGetDeviceProperties(&prop, device_id);
    error = cudaSetDevice(device_id);

    // size_t logn = 5;
    // size_t n = 1 << logn;
    // size_t max_bsz = n << 1;

    // size_t batch_size = n;
    // libstl::vector<scalar_t> data;
    // new (&data) libstl::vector<scalar_t>(n*batch_size);

    // size_t total_num = n*batch_size;
    // size_t thread_num = 32;
    // size_t block_num = total_num / thread_num;
    // if(block_num == 0){
    //     block_num = 1;
    //     thread_num = total_num;
    // }
    // create_V<<<block_num, thread_num>>>(data.gv);

    // // 参数
    // double target_distance = 0.07;
    // size_t n0 = (size_t) (1.0 / target_distance) - 1;   // 阈值
    // double alpha = 0.238, r = 1.72;   // 
    // size_t cn = 10, dn = 20;   // degree

    // linear_encode<scalar_t> linear_encode(n, n0, alpha, r, cn, dn, max_bsz);


    // libstl::vector<scalar_t> res1;
    // new (&res1) libstl::vector<scalar_t>(2*n*2*n);

    // libstl::vector<scalar_t> res;
    // new (&res) libstl::vector<scalar_t>(batch_size*2*n);
    // libstl::vector<scalar_t> res_trans;
    // new (&res_trans) libstl::vector<scalar_t>(batch_size*2*n);


    // cudaEvent_t     start, stop;
    // float   elapsedTime;
    // cudaEventCreate( &start );
    // cudaEventCreate( &stop );
    // cudaEventRecord(start, 0);

    // int count = 10;
    // for(int i=0;i<count;i++){

    //     // libstl::vector<scalar_t> res;
    //     // new (&res) libstl::vector<scalar_t>(batch_size*2*n);
    //     // libstl::vector<scalar_t> res_trans;
    //     // new (&res_trans) libstl::vector<scalar_t>(batch_size*2*n);

    //     // linear_encode.encode(data, batch_size, res);
    //     // // test1<<<1,1>>>(res.gv);

    //     // linear_encode.trans(res, res_trans, batch_size, 2*n);
    //     // // test1<<<1,1>>>(res_trans.gv);

    //     // libstl::vector<scalar_t> res1;
    //     // new (&res1) libstl::vector<scalar_t>(2*n*2*n);

    //     // linear_encode.encode(res_trans, 2*n, res1);
    //     // // test1<<<1,1>>>(res1.gv);

    //     // libstl::vector<scalar_t> res;
    //     // new (&res) libstl::vector<scalar_t>(batch_size*2*n);
    //     // libstl::vector<scalar_t> res_trans;
    //     // new (&res_trans) libstl::vector<scalar_t>(batch_size*2*n);
    //     linear_encode.encode(data, batch_size, res, res_trans);
    //     // test1<<<1,1>>>(res.gv);
    //     // test1<<<1,1>>>(res_trans.gv);

    //     // libstl::vector<scalar_t> res1;
    //     // new (&res1) libstl::vector<scalar_t>(2*n*2*n);

    //     linear_encode.encode(res_trans, 2*n, res1);

    //     // test1<<<1,1>>>(res1.gv);
    // }
    // cudaEventRecord(stop, 0);
    // cudaEventSynchronize( stop );
    // cudaEventElapsedTime( &elapsedTime,start, stop ) ;
    // printf( "Time to generate:  %3.3f ms\n", elapsedTime/count );



    // cudaEvent_t     start, stop;
    // float   elapsedTime;
    // cudaEventCreate( &start );
    // cudaEventCreate( &stop );
    // cudaEventRecord(start, 0);

    // int count = 1;
    // for(int i=0;i<count;i++){
    //     linear_encode.encode(data, batch_size);
    //     // test1<<<1,1>>>(res.gv);
    // }

    // cudaEventRecord(stop, 0);
    // cudaEventSynchronize( stop );
    // cudaEventElapsedTime( &elapsedTime,start, stop ) ;
    // printf( "Time to generate:  %3.3f ms\n", elapsedTime/count );

    size_t logn = 20;
    size_t n = 1 << logn;
    size_t max_bsz = 1;

    double target_distance = 0.07;
    size_t n0 = (size_t) (1.0 / target_distance) - 1;   // 阈值
    double alpha = 0.238, r = 1.72;   // 
    size_t cn = 10, dn = 20;   // degree

    linear_encode<scalar_t> linear_encode(n, n0, alpha, r, cn, dn, max_bsz);

    libstl::vector<scalar_t> data;
    new (&data) libstl::vector<scalar_t>(n);
    libstl::vector<scalar_t> res1;
    new (&res1) libstl::vector<scalar_t>(2*n);


    cudaEvent_t     start, stop;
    float   elapsedTime;
    cudaEventCreate( &start );
    cudaEventCreate( &stop );
    cudaEventRecord(start, 0);

    int count = 10;
    for(int i=0;i<count;i++){
        // linear_encode.encode(data, batch_size, res, res_trans);

        linear_encode.encode(data, 1, res1);

    }
    cudaEventRecord(stop, 0);
    cudaEventSynchronize( stop );
    cudaEventElapsedTime( &elapsedTime,start, stop ) ;
    printf( "Time to generate:  %3.3f ms\n", elapsedTime/count );


    cudaDeviceReset();
}