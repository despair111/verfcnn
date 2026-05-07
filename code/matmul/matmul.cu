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
    printf("%lu\n", data[1]);
    // printf("%lu\n", data[2]);
}


template<typename FieldT> 
__global__ void test1(libstl::vector<FieldT>* data){
    printf("--------------------------\n");
    printf("%lu\n", (*data)[0]);
    printf("%lu\n", (*data)[1]);
    printf("%lu\n", (*data)[2]);
    printf("%lu\n", (*data)[20]);
    // printf("%lu\n", (*data)[262143]);
    // printf("%lu\n", FieldT::from(19*1024 + 1023));
}

template<typename FieldT> 
__global__ void test1_1(libstl::vector<FieldT>* data){
    printf("--------------------------\n");
    printf("%lu\n", (*data)[0]);
    printf("%lu\n", (*data)[1]);
    printf("%lu\n", (*data)[2]);
    printf("%lu\n", (*data)[3]);
    printf("%lu\n", (*data)[4]);
    printf("%lu\n", (*data)[5]);
    printf("%lu\n", (*data)[6]);
    printf("%lu\n", (*data)[7]);
    // printf("%lu\n", (*data)[19*1024 + 1023]);
    // printf("%lu\n", FieldT::from(19*1024 + 1023));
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
__global__ void create_matmul_C(libstl::vector<FieldT>* A, libstl::vector<FieldT>* B, libstl::vector<FieldT>* C, size_t m, size_t n ,size_t k){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t m_idx = idx / n;
    size_t n_idx = idx % n;
    FieldT res = FieldT::zero();
    for(int i=0;i<k;i++){
        res = res + (*A)[m_idx * k + i] * (*B)[i * n + n_idx]; 
    }
    // if(idx == 262143){
    //     // printf("--------------------------\n");
    //     // for(int i=0;i<k;i++){
    //     //     printf("%lu\n", (*A)[m_idx * k + i]);
    //     // }
    //     // printf("--------------------------\n");
    //     // for(int i=0;i<k;i++){
    //     //     printf("%lu\n", (*B)[i * n + n_idx]);
    //     // }
    //     // printf("%lu\n", res);
    //     printf("--------------------------\n");
    //     FieldT res0 = FieldT::zero();
    //     for(int i=0;i<k/2;i++){
    //         res0 = res0 + (*A)[m_idx * k + i] * (*B)[i * n + n_idx];
    //     }
    //     printf("%lu\n", res0);
    //     FieldT res1 = FieldT::zero();
    //     for(int i=k/2;i<k;i++){
    //         res1 = res1 + (*A)[m_idx * k + i] * (*B)[i * n + n_idx];
    //     }
    //     printf("%lu\n", res1);
    //     printf("%lu\n", res);
    //     printf("--------------------------\n");
    // }
    (*C)[idx] = res;
}

template<typename FieldT> 
__global__ void init_FieldT_1(FieldT *data, uint32_t num){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if(tid < 1){
        data[tid] = FieldT::zero();
    }else{
        data[tid] = FieldT::from(num);
    }
}

template<typename FieldT> 
__global__ void gpu_cal_data(libstl::vector<FieldT> *dst, libstl::vector<FieldT> *src, size_t total_num){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < total_num){
        (*dst)[idx] = (*src)[idx];
    }
}

#include "matmul_verifier/matmul_verifier.cuh"
#include "matmul_prover/matmul_prover.cuh"

#include "../sumcheck/prover/sumcheck_prover.cuh"
#include "../sumcheck/verifier/sumcheck_verifier.cuh"

#include "../batch_commit/merkle_tree/merkle_tree.cuh" 
#include "../batch_commit/linear_encode/linear_encode.cuh" 

#include "/data2/cyx/verfcnn/code/pipeline/pipeline_commit/pipeline_linear_encode/pipeline_linear_encode.cuh"
#include "/data2/cyx/verfcnn/code/pipeline/pipeline_commit/pipeline_merkle_tree/pipeline_merkle_tree.cuh"

#include "../batch_commit/commit_prover/commit_prover.cuh"
#include "../batch_commit/commit_verifier/commit_verifier.cuh"


int main(){
    // m*k  k*n ==> m*n
    int device_id = 1;
    cudaDeviceProp prop;
    cudaError_t error = cudaGetDeviceProperties(&prop, device_id);
    error = cudaSetDevice(device_id);

    size_t logm = 0;
    size_t logk = 12;
    size_t logn = 4;

    size_t m = 1 << logm;
    size_t k = 1 << logk;
    size_t n = 1 << logn;

    size_t total_num = m*k;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    libstl::vector<scalar_t> A;
    new (&A) libstl::vector<scalar_t>(m*k);
    create_V<<<block_num, thread_num>>>(A.gv);

    total_num = k*n;
    thread_num = 32;
    block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    libstl::vector<scalar_t> B;
    new (&B) libstl::vector<scalar_t>(k*n);
    create_V<<<block_num, thread_num>>>(B.gv);


    total_num = m*n;
    thread_num = 32;
    block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    libstl::vector<scalar_t> C;
    new (&C) libstl::vector<scalar_t>(m*n);
    // create_matmul_C<<<block_num, thread_num>>>(A.gv, B.gv, C.gv, m, n ,k);
    // printf("%d\n", (int)total_num);
    // test1<<<1,1>>>(C.gv);

    cudaEvent_t     start, stop;
    float   elapsedTime;
    cudaEventCreate( &start );
    cudaEventCreate( &stop );
    cudaEventRecord(start, 0);

    int count = 2;
    for(int i=0;i<count;i++){
        matmul_prover<scalar_t> p(logm, logk, logn);
        matmul_verifier<scalar_t> v(logm, logk, logn);

        p.read_data(A,B,C);
        v.gen_random_rmrn();
        p.get_rmrn(v.rm, v.rn);

        sumcheck_prover<scalar_t> p0(logk, k);
        sumcheck_verifier<scalar_t> v0(logk, k);

        size_t logk0 = logk / 2;
        size_t flag = 0;
        if(logk % 2 == 1){
            logk0 += 1;
            flag = 1;
        }
        size_t k0 = 1 << logk0;

        double target_distance = 0.07;
        size_t n0 = (size_t) (1.0 / target_distance) - 1;   
        double alpha = 0.238, r_mat = 1.72;   
        size_t cn = 10, dn = 20; 
        pipeline_linear_encode<scalar_t> linear_encode(k0, n0, alpha, r_mat, cn, dn, 2*k0);
        pipeline_merkle_tree<scalar_t> mt(logk0+1, k0*2);
        commit_prover<scalar_t> comm_p(logk0*2);
        commit_verifier<scalar_t> comm_v(logk0*2);

        v0.read_H(p.C);
        v0.read_VB(p.A, p.B[p.B_flag], k);
        p0.read_VB(p.A, p.B[p.B_flag], k);
        // test1_1<<<1,1>>>(p.A.gv);
        // test1_1<<<1,1>>>(p.B[p.B_flag].gv);
        v0.set_idx();

        for(int i=0;i<logk;i++){
            scalar_t *rv = v0.gen_random_value();
            scalar_t *res = p0.cal_poly(rv, logk-i);
            // test0<<<1,1>>>(res);
            v0.check(res);
        }


        size_t type = 0;   // type=0 sumcheck commit   type=1 logup commit
        if(flag == 0){
            comm_p.read_data(p.A, v0.gpu_random_value, type);
        }else{
            libstl::vector<scalar_t> V1;
            new (&V1) libstl::vector<scalar_t>(2*k);
            total_num = 2 * k;
            thread_num = 32;
            block_num = total_num / thread_num;
            if(block_num == 0){
                block_num = 1;
                thread_num = total_num;
            } 
            gpu_cal_data<<<block_num, thread_num>>>(V1.gv, p.A.gv, total_num);

            scalar_t *r1;
            cudaMalloc((void**)&r1, (logn+1) * sizeof(scalar_t));
            init_FieldT_1<<<1,logk+1>>>(r1, 2);
            comm_p.read_data(V1, r1, type);

        }
        comm_p.commit(linear_encode, mt);
        libstl::vector<scalar_t> gamma0 = comm_v.gen_gamma0();
        comm_p.read_gamma0_and_cal(gamma0);
        comm_v.eval(linear_encode, mt, comm_p.C1, comm_p.C1_trans, comm_p.C2_trans, comm_p.c_gamma0, comm_p.c_1, comm_p.y_gamma0, comm_p.y_1, comm_p.r0, comm_p.r1, comm_p.Root_idx);
        
        libstl::vector<scalar_t> res1;
        new (&res1) libstl::vector<scalar_t>(1);
        gpu_read_data<<<1,1>>>(comm_v.y.gv, res1.gv, 1);

        if(flag == 0){
            comm_p.read_data(p.B[p.B_flag], v0.gpu_random_value, type);
        }else{
            libstl::vector<scalar_t> V1;
            new (&V1) libstl::vector<scalar_t>(2*k);
            total_num = 2 * k;
            thread_num = 32;
            block_num = total_num / thread_num;
            if(block_num == 0){
                block_num = 1;
                thread_num = total_num;
            } 
            gpu_cal_data<<<block_num, thread_num>>>(V1.gv, p.B[p.B_flag].gv, total_num);

            scalar_t *r1;
            cudaMalloc((void**)&r1, (logn+1) * sizeof(scalar_t));
            init_FieldT_1<<<1,logk+1>>>(r1, 2);
            comm_p.read_data(V1, r1, type);

        }
        comm_p.commit(linear_encode, mt);
        gamma0 = comm_v.gen_gamma0();
        comm_p.read_gamma0_and_cal(gamma0);
        comm_v.eval(linear_encode, mt, comm_p.C1, comm_p.C1_trans, comm_p.C2_trans, comm_p.c_gamma0, comm_p.c_1, comm_p.y_gamma0, comm_p.y_1, comm_p.r0, comm_p.r1, comm_p.Root_idx);

        v0.final_check_1(res1, comm_v.y);

        // p.free();
        // v.free();

        // p0.free();
        // v0.free();
        // linear_encode.free();
        // mt.free();
        // comm_p.free();
        // comm_v.free();


    }


    cudaEventRecord(stop, 0);
    cudaEventSynchronize( stop );
    cudaEventElapsedTime( &elapsedTime,start, stop ) ;
    printf( "Time to generate:  %3.3f ms\n", elapsedTime/count );

    cudaDeviceReset();

}




/* ------------------------------- pybind API --------------------------------- */

template<typename FieldT> 
__global__ void gpu_read_data_from_torchtensor(libstl::vector<FieldT> *dst, int *src, size_t total_num){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx <total_num){
        if(src[idx] >= 0){
            (*dst)[idx] = FieldT::from((size_t)(src[idx]));
        }else{
            (*dst)[idx] = FieldT::zero() - FieldT::from((size_t)(-src[idx]));
        }
    }
}


// int zk_linear_prove(
//     torch::Tensor x,
//     torch::Tensor w,
//     torch::Tensor y,
//     int logmm, 
//     int logkk,
//     int lognn,
//     int device
// ){
//     TORCH_CHECK(x.is_cuda(), "Tensor x must be a CUDA tensor");
//     TORCH_CHECK(w.is_cuda(), "Tensor w must be a CUDA tensor");
//     TORCH_CHECK(y.is_cuda(), "Tensor y must be a CUDA tensor");

//     cudaDeviceProp prop;
//     cudaError_t error = cudaGetDeviceProperties(&prop, device);
//     error = cudaSetDevice(device);

//     size_t logm = size_t(logmm);
//     size_t logk = size_t(logkk);
//     size_t logn = size_t(lognn);

//     size_t m = 1 << logm;
//     size_t k = 1 << logk;
//     size_t n = 1 << logn;

//     size_t total_num = m*k;
//     size_t thread_num = 32;
//     size_t block_num = total_num / thread_num;
//     if(block_num == 0){
//         block_num = 1;
//         thread_num = total_num;
//     }
//     libstl::vector<scalar_t> A;
//     new (&A) libstl::vector<scalar_t>(m*k);
//     // printf("%d\n",m);
//     // printf("%d\n",k);
//     // printf("%d\n",n);
//     gpu_read_data_from_torchtensor<<<block_num, thread_num>>>(A.gv, x.data_ptr<int>(), total_num);
//     // create_V<<<block_num, thread_num>>>(A.gv);

//     total_num = k*n;
//     thread_num = 32;
//     block_num = total_num / thread_num;
//     if(block_num == 0){
//         block_num = 1;
//         thread_num = total_num;
//     }
//     libstl::vector<scalar_t> B;
//     new (&B) libstl::vector<scalar_t>(k*n);
//     gpu_read_data_from_torchtensor<<<block_num, thread_num>>>(B.gv, w.data_ptr<int>(), total_num);
//     // create_V<<<block_num, thread_num>>>(B.gv);


//     total_num = m*n;
//     thread_num = 32;
//     block_num = total_num / thread_num;
//     if(block_num == 0){
//         block_num = 1;
//         thread_num = total_num;
//     }
//     libstl::vector<scalar_t> C;
//     new (&C) libstl::vector<scalar_t>(m*n);
//     gpu_read_data_from_torchtensor<<<block_num, thread_num>>>(C.gv, y.data_ptr<int>(), total_num);
//     // create_matmul_C<<<block_num, thread_num>>>(A.gv, B.gv, C.gv, m, n ,k);
//     // printf("%d\n", (int)total_num);
//     // test1<<<1,1>>>(C.gv);

//     matmul_prover<scalar_t> p(logm, logk, logn);
//     matmul_verifier<scalar_t> v(logm, logk, logn);

//     p.read_data(A,B,C);
//     v.gen_random_rmrn();
//     p.get_rmrn(v.rm, v.rn);

//     sumcheck_prover<scalar_t> p0(logk, k);
//     sumcheck_verifier<scalar_t> v0(logk, k);

//     size_t logk0 = logk / 2;
//     size_t flag = 0;
//     if(logk % 2 == 1){
//         logk0 += 1;
//         flag = 1;
//     }
//     size_t k0 = 1 << logk0;

//     double target_distance = 0.07;
//     size_t n0 = (size_t) (1.0 / target_distance) - 1;   
//     double alpha = 0.238, r_mat = 1.72;   
//     size_t cn = 10, dn = 20; 
//     linear_encode<scalar_t> linear_encode(k0, n0, alpha, r_mat, cn, dn, 2*k0);
//     merkle_tree<scalar_t> mt(logk0+1, k0*2);
//     commit_prover<scalar_t> comm_p(logk0*2);
//     commit_verifier<scalar_t> comm_v(logk0*2);

//     v0.read_H(p.C);
//     v0.read_VB(p.A, p.B[p.B_flag], k);
//     p0.read_VB(p.A, p.B[p.B_flag], k);
//     // test1_1<<<1,1>>>(p.A.gv);
//     // test1_1<<<1,1>>>(p.B[p.B_flag].gv);
//     v0.set_idx();

//     for(int i=0;i<logk;i++){
//         scalar_t *rv = v0.gen_random_value();
//         scalar_t *res = p0.cal_poly(rv, logk-i);
//         // test0<<<1,1>>>(res);
//         v0.check(res);
//     }


//     size_t type = 0;   // type=0 sumcheck commit   type=1 logup commit
//     if(flag == 0){
//         comm_p.read_data(p.A, v0.gpu_random_value, type);
//     }else{
//         libstl::vector<scalar_t> V1;
//         new (&V1) libstl::vector<scalar_t>(2*k);
//         total_num = 2 * k;
//         thread_num = 32;
//         block_num = total_num / thread_num;
//         if(block_num == 0){
//             block_num = 1;
//             thread_num = total_num;
//         } 
//         gpu_cal_data<<<block_num, thread_num>>>(V1.gv, p.A.gv, total_num);

//         scalar_t *r1;
//         cudaMalloc((void**)&r1, (logn+1) * sizeof(scalar_t));
//         init_FieldT_1<<<1,logk+1>>>(r1, 2);
//         comm_p.read_data(V1, r1, type);

//     }
//     comm_p.commit(linear_encode, mt);
//     libstl::vector<scalar_t> gamma0 = comm_v.gen_gamma0();
//     comm_p.read_gamma0_and_cal(gamma0);
//     comm_v.eval(linear_encode, mt, comm_p.C1, comm_p.C1_trans, comm_p.C2_trans, comm_p.c_gamma0, comm_p.c_1, comm_p.y_gamma0, comm_p.y_1, comm_p.r0, comm_p.r1, comm_p.Root_idx);
    
//     libstl::vector<scalar_t> res1;
//     new (&res1) libstl::vector<scalar_t>(1);
//     gpu_read_data<<<1,1>>>(comm_v.y.gv, res1.gv, 1);

//     if(flag == 0){
//         comm_p.read_data(p.B[p.B_flag], v0.gpu_random_value, type);
//     }else{
//         libstl::vector<scalar_t> V1;
//         new (&V1) libstl::vector<scalar_t>(2*k);
//         total_num = 2 * k;
//         thread_num = 32;
//         block_num = total_num / thread_num;
//         if(block_num == 0){
//             block_num = 1;
//             thread_num = total_num;
//         } 
//         gpu_cal_data<<<block_num, thread_num>>>(V1.gv, p.B[p.B_flag].gv, total_num);

//         scalar_t *r1;
//         cudaMalloc((void**)&r1, (logn+1) * sizeof(scalar_t));
//         init_FieldT_1<<<1,logk+1>>>(r1, 2);
//         comm_p.read_data(V1, r1, type);

//     }
//     comm_p.commit(linear_encode, mt);
//     gamma0 = comm_v.gen_gamma0();
//     comm_p.read_gamma0_and_cal(gamma0);
//     comm_v.eval(linear_encode, mt, comm_p.C1, comm_p.C1_trans, comm_p.C2_trans, comm_p.c_gamma0, comm_p.c_1, comm_p.y_gamma0, comm_p.y_1, comm_p.r0, comm_p.r1, comm_p.Root_idx);

//     v0.final_check_1(res1, comm_v.y);

//     p.free();
//     v.free();

//     p0.free();
//     v0.free();
//     linear_encode.free();
//     mt.free();
//     comm_p.free();
//     comm_v.free();

//     A.free();
//     B.free();
//     C.free();
//     res1.free();

//     return 1;

// }




