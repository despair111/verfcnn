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

template<typename FieldT> 
__global__ void init_FieldT_1(FieldT *data, uint32_t num){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    // data[tid] = FieldT::zero();
    if(tid < 2){
        data[tid] = FieldT::zero();
    }else{
        data[tid] = FieldT::from(num);
    }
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
    printf("%lu\n", (*data)[3]);
    printf("%lu\n", (*data)[20]);
}

template<typename FieldT> 
__global__ void test1_1(libstl::vector<FieldT>* data){
    printf("--------------------------\n");
    printf("%lu\n", (*data)[0]);
    // printf("%lu\n", (*data)[1]);
    // printf("%lu\n", (*data)[2]);
    // printf("%lu\n", (*data)[20]);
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


template<typename FieldT> 
__global__ void create_p_q_data(libstl::vector<FieldT>* p, size_t half){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < half){
        (*p)[idx] = FieldT::from(3);
    }else{
        (*p)[idx] = FieldT::from(0) - FieldT::from(3);
    }
}

#include "merkle_tree/merkle_tree.cuh" 
#include "linear_encode/linear_encode.cuh" 
#include "/data2/cyx/verfcnn/code/pipeline/pipeline_commit/pipeline_linear_encode/pipeline_linear_encode.cuh"
#include "/data2/cyx/verfcnn/code/pipeline/pipeline_commit/pipeline_merkle_tree/pipeline_merkle_tree.cuh"
#include "commit_prover/commit_prover.cuh"
#include "commit_verifier/commit_verifier.cuh"


int main(){
    int device_id = 1;
    cudaDeviceProp prop;
    cudaError_t error = cudaGetDeviceProperties(&prop, device_id);
    error = cudaSetDevice(device_id);

    size_t logk = 11;
    size_t logn = 2 * logk;
    size_t k = 1 << logk;
    size_t n = 1 << logn;

    libstl::vector<scalar_t> data;
    new (&data) libstl::vector<scalar_t>(n);

    size_t total_num = n;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    // create_V<<<block_num, thread_num>>>(data.gv);
    create_p_q_data<<<block_num, thread_num>>>(data.gv, n >> 1);

    scalar_t *r;
    cudaMalloc((void**)&r, logn * sizeof(scalar_t));
    init_FieldT<<<1,logn>>>(r,2);
    // init_FieldT_1<<<1,logn>>>(r,2);
    // test0<<<1,1>>>(r);

    double target_distance = 0.07;
    size_t n0 = (size_t) (1.0 / target_distance) - 1;   
    double alpha = 0.238, r_mat = 1.72;   
    size_t cn = 10, dn = 20;   

    linear_encode<scalar_t> linear_encode(k, n0, alpha, r_mat, cn, dn, 2*k);
    merkle_tree<scalar_t> mt(logk+1, k*2);

    pipeline_linear_encode<scalar_t> pipeline_linear_encode(k, n0, alpha, r_mat, cn, dn, 2*k);
    pipeline_merkle_tree<scalar_t> pmt(logk+1, k*2);

    commit_prover<scalar_t> comm_p(logn);
    commit_verifier<scalar_t> comm_v(logn);

    cudaEvent_t     start, stop;
    float   elapsedTime;
    cudaEventCreate( &start );
    cudaEventCreate( &stop );
    cudaEventRecord(start, 0);

    int count = 2;
    for(int i=0;i<count;i++){
        size_t type = 1;   // type=0 sumcheck commit   type=1 logup commit
        comm_p.read_data(data, r, type);
        // comm_p.commit(linear_encode, mt);
        comm_p.commit(pipeline_linear_encode, pmt);
        libstl::vector<scalar_t> gamma0 = comm_v.gen_gamma0();
        comm_p.read_gamma0_and_cal(gamma0);
        // comm_v.eval(linear_encode, mt, comm_p.C1, comm_p.C1_trans, comm_p.C2_trans, comm_p.c_gamma0, comm_p.c_1, comm_p.y_gamma0, comm_p.y_1, comm_p.r0, comm_p.r1, comm_p.Root_idx);
        comm_v.eval(pipeline_linear_encode, pmt, comm_p.C1, comm_p.C1_trans, comm_p.C2_trans, comm_p.c_gamma0, comm_p.c_1, comm_p.y_gamma0, comm_p.y_1, comm_p.r0, comm_p.r1, comm_p.Root_idx);
    }
    

    cudaEventRecord(stop, 0);
    cudaEventSynchronize( stop );
    cudaEventElapsedTime( &elapsedTime,start, stop ) ;
    printf( "Time to generate:  %3.3f ms\n", elapsedTime/count );

    // test1<<<1,1>>>(gamma0.gv);




    cudaDeviceReset();
}