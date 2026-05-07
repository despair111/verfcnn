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
    // printf("%lu\n", data[0] + data[1]);
}

template<typename FieldT> 
__global__ void test0_0(FieldT *data){
    printf("--------------------------\n");
    printf("%lu\n", data[0]);
    printf("%lu\n", data[1]);
    printf("%lu\n", data[2]);
    printf("%lu\n", data[3]);
}


template<typename FieldT> 
__global__ void test1(libstl::vector<FieldT>* data){
    printf("--------------------------\n");
    printf("%lu\n", (*data)[0]);
    printf("%lu\n", (*data)[1]);
    printf("%lu\n", (*data)[2]);
    printf("%lu\n", (*data)[3]);
    // printf("%lu\n", (*data)[0] + (*data)[2]);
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
__global__ void create_p_q_data(libstl::vector<FieldT>* p, libstl::vector<FieldT>* q, size_t half){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    (*q)[idx] = FieldT::from(2);
    if(idx < half){
        (*p)[idx] = FieldT::from(3);
    }else{
        (*p)[idx] = FieldT::from(0) - FieldT::from(3);
    }
}

#include "logup_verifier/logup_verifier.cuh"
#include "logup_prover/logup_prover.cuh"

#include "../batch_commit/merkle_tree/merkle_tree.cuh" 
#include "../batch_commit/linear_encode/linear_encode.cuh" 

#include "/data2/cyx/verfcnn/code/pipeline/pipeline_commit/pipeline_linear_encode/pipeline_linear_encode.cuh"
#include "/data2/cyx/verfcnn/code/pipeline/pipeline_commit/pipeline_merkle_tree/pipeline_merkle_tree.cuh"

#include "../batch_commit/commit_prover/commit_prover.cuh"
#include "../batch_commit/commit_verifier/commit_verifier.cuh"

template<typename FieldT> 
void logup_protocol(logup_prover<FieldT> p, logup_verifier<FieldT> v, libstl::vector<FieldT> p_data, libstl::vector<FieldT> q_data, size_t logn){
    p.read_p_q_data(p_data, q_data);

    v.read_send_p_q(p.send_p, p.send_q);
    FieldT *r = v.gen_random_r();
    FieldT *lambda = v.gen_random_lambda();
    for(int i=1;i<logn;i++){
    // for(size_t i=1;i<3;i++){
        p.read_r_lambda(r, lambda, i);
        // sumcheck
        for(size_t k=0;k<i;k++){
            // start
            // Lk ---> 1<<i
            // p,q ---> 1<<(i+1)
            FieldT *one_rho = v.gen_random_rho();
            FieldT *poly_res = p.cal_poly(one_rho, i, k);
            v.check(poly_res, i, k);
            
        }
        v.read_send_p_q(p.send_p, p.send_q);
        r = v.gen_random_r();

        if(i == logn-1){
            
        }else{
            lambda = v.gen_random_lambda();
        }
    }


}

template<typename FieldT> 
__global__ void gpu_cal_data(libstl::vector<FieldT> *dst, libstl::vector<FieldT> *src, size_t total_num){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < total_num){
        (*dst)[idx] = (*src)[idx];
    }
}

template<typename FieldT> 
__global__ void gpu_cal_random(FieldT *dst, FieldT *src){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx == 0){
        dst[idx] = FieldT::zero();
    }else{
        dst[idx] = src[idx-1];
    }
}



int main(){
    int device_id = 1;
    cudaDeviceProp prop;
    cudaError_t error = cudaGetDeviceProperties(&prop, device_id);
    error = cudaSetDevice(device_id);

    size_t logn = 13;
    size_t n = 1 << logn;

    libstl::vector<scalar_t> p_data;
    new (&p_data) libstl::vector<scalar_t>(n);
    libstl::vector<scalar_t> q_data;
    new (&q_data) libstl::vector<scalar_t>(n);

    size_t total_num = n;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    create_p_q_data<<<block_num, thread_num>>>(p_data.gv, q_data.gv, n >> 1);

    scalar_t *H;
    cudaMalloc((void**)&H, 1 * sizeof(scalar_t));

    // size_t sum_bytes;
    // void* sum_storage = libstl::alg_sum(H, p_data, sum_bytes);
    // libstl::alg_sum(H, p_data, sum_storage, sum_bytes);
    // test0<<<1,1>>>(H);


    cudaEvent_t     start, stop;
    float   elapsedTime;
    cudaEventCreate( &start );
    cudaEventCreate( &stop );
    cudaEventRecord(start, 0);

    int count = 2;
    for(int i=0;i<count;i++){
        logup_prover<scalar_t> p(logn);
        logup_verifier<scalar_t> v(logn);

        double target_distance = 0.07;
        size_t n0 = (size_t) (1.0 / target_distance) - 1;   
        double alpha = 0.238, r_mat = 1.72;   
        size_t cn = 10, dn = 20;  

        size_t logk = logn / 2;
        size_t flag = 0;
        if(logn % 2 == 1){
            logk += 1;
            flag = 1;
        } 
        size_t k = 1 << logk;

        pipeline_linear_encode<scalar_t> linear_encode(k, n0, alpha, r_mat, cn, dn, 2*k);
        pipeline_merkle_tree<scalar_t> mt(logk+1, k*2);

        commit_prover<scalar_t> comm_p(logk*2);
        commit_verifier<scalar_t> comm_v(logk*2);

        logup_protocol(p, v, p_data, q_data, logn);

        size_t type = 1;   // type=0 sumcheck commit   type=1 logup commit
        if(flag == 0){
            comm_p.read_data(p_data, v.r_n, type);
        }else{
            libstl::vector<scalar_t> data;
            new (&data) libstl::vector<scalar_t>(2*n);
            total_num = n;
            thread_num = 32;
            block_num = total_num / thread_num;
            if(block_num == 0){
                block_num = 1;
                thread_num = total_num;
            }
            gpu_cal_data<<<block_num, thread_num>>>(data.gv, p_data.gv, total_num);
            scalar_t *rr;
            cudaMalloc((void**)&rr, logk * 2 * sizeof(scalar_t));
            gpu_cal_random<<<1,logk * 2>>>(rr, v.r_n);
            comm_p.read_data_logup(data, rr, type);
    
            // data.free();
            // cudaFree(rr);
            // rr = nullptr;
        }
        // comm_p.read_data(p_data, v.r_n, type);
        comm_p.commit(linear_encode, mt);
        libstl::vector<scalar_t> gamma0 = comm_v.gen_gamma0();
        comm_p.read_gamma0_and_cal(gamma0);
        comm_v.eval(linear_encode, mt, comm_p.C1, comm_p.C1_trans, comm_p.C2_trans, comm_p.c_gamma0, comm_p.c_1, comm_p.y_gamma0, comm_p.y_1, comm_p.r0, comm_p.r1, comm_p.Root_idx);

        v.final_check_p(comm_v.y);

        if(flag == 0){
            comm_p.read_data(q_data, v.r_n, type);
        }else{
            libstl::vector<scalar_t> data;
            new (&data) libstl::vector<scalar_t>(2*n);
            total_num = n;
            thread_num = 32;
            block_num = total_num / thread_num;
            if(block_num == 0){
                block_num = 1;
                thread_num = total_num;
            }
            gpu_cal_data<<<block_num, thread_num>>>(data.gv, q_data.gv, total_num);
            scalar_t *rr;
            cudaMalloc((void**)&rr, logk * 2 * sizeof(scalar_t));
            gpu_cal_random<<<1,logk * 2>>>(rr, v.r_n);
            comm_p.read_data_logup(data, rr, type);
    
            // data.free();
            // cudaFree(rr);
            // rr = nullptr;
        }
        // comm_p.read_data(q_data, v.r_n, type);
        comm_p.commit(linear_encode, mt);
        gamma0 = comm_v.gen_gamma0();
        comm_p.read_gamma0_and_cal(gamma0);
        comm_v.eval(linear_encode, mt, comm_p.C1, comm_p.C1_trans, comm_p.C2_trans, comm_p.c_gamma0, comm_p.c_1, comm_p.y_gamma0, comm_p.y_1, comm_p.r0, comm_p.r1, comm_p.Root_idx);

        v.final_check_q(comm_v.y);

        // p.free();
        // v.free();
        // linear_encode.free();
        // mt.free();
        // comm_v.free();
        // comm_p.free();
    }

    cudaEventRecord(stop, 0);
    cudaEventSynchronize( stop );
    cudaEventElapsedTime( &elapsedTime,start, stop ) ;
    printf( "Time to generate:  %3.3f ms\n", elapsedTime/count );

    cudaDeviceReset();
}



// 以下可以进行时间对比
// cudaEvent_t     start, stop;
// float   elapsedTime;
// cudaEventCreate( &start );
// cudaEventCreate( &stop );
// cudaEventRecord(start, 0);

// for(int i=0;i<10;i++){
//     create_B<<<block_num, thread_num>>>(B.gv, u, beta);
// }

// cudaEventRecord(stop, 0);
// cudaEventSynchronize( stop );
// cudaEventElapsedTime( &elapsedTime,start, stop ) ;
// printf( "Time to generate:  %3.3f ms\n", elapsedTime );

// libstl::vector<scalar_t> B_prefix;
// new (&B_prefix) libstl::vector<scalar_t>(n);

// cudaEventRecord(start, 0);

// for(int i=0;i<10;i++){
//     create_B_prefix<<<block_num, thread_num>>>(B_prefix.gv, u, beta);
// }

// cudaEventRecord(stop, 0);
// cudaEventSynchronize( stop );
// cudaEventElapsedTime( &elapsedTime,start, stop ) ;
// printf( "Time to generate:  %3.3f ms\n", elapsedTime );
// test2<<<1,1>>>(B.gv, B_prefix.gv);

template<typename FieldT> 
__global__ void gpu_read_pq_from_torchtensor(libstl::vector<FieldT> *dst, int *src, size_t total_num){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx <total_num){
        int tmp = src[idx];
        if(tmp >= 0){
            (*dst)[idx] = FieldT::from((size_t)(tmp));
        }else{
            (*dst)[idx] = FieldT::zero() - FieldT::from((size_t)(-tmp));
        }
    }
}


// int zk_logup_prove(
//     torch::Tensor x,
//     torch::Tensor y,
//     int lognn,
//     int device
// ){
//     TORCH_CHECK(x.is_cuda(), "Tensor x must be a CUDA tensor");
//     TORCH_CHECK(y.is_cuda(), "Tensor x must be a CUDA tensor");

//     cudaDeviceProp prop;
//     cudaError_t error = cudaGetDeviceProperties(&prop, device);
//     error = cudaSetDevice(device);

//     size_t logn = (size_t)(lognn);
//     size_t n = 1 << logn;

//     libstl::vector<scalar_t> p_data;
//     new (&p_data) libstl::vector<scalar_t>(n);
//     libstl::vector<scalar_t> q_data;
//     new (&q_data) libstl::vector<scalar_t>(n);

//     size_t total_num = n;
//     size_t thread_num = 32;
//     size_t block_num = total_num / thread_num;
//     if(block_num == 0){
//         block_num = 1;
//         thread_num = total_num;
//     }
//     gpu_read_pq_from_torchtensor<<<block_num, thread_num>>>(p_data.gv, x.data_ptr<int>(), total_num);
//     gpu_read_pq_from_torchtensor<<<block_num, thread_num>>>(q_data.gv, y.data_ptr<int>(), total_num);
//     // create_p_q_data<<<block_num, thread_num>>>(p_data.gv, q_data.gv, n >> 1);

//     scalar_t *H;
//     cudaMalloc((void**)&H, 1 * sizeof(scalar_t));

//     logup_prover<scalar_t> p(logn);
//     logup_verifier<scalar_t> v(logn);

//     double target_distance = 0.07;
//     size_t n0 = (size_t) (1.0 / target_distance) - 1;   
//     double alpha = 0.238, r_mat = 1.72;   
//     size_t cn = 10, dn = 20;  

//     size_t logk = logn / 2;
//     size_t flag = 0;
//     if(logn % 2 == 1){
//         logk += 1;
//         flag = 1;
//     } 
//     size_t k = 1 << logk;

//     linear_encode<scalar_t> linear_encode(k, n0, alpha, r_mat, cn, dn, 2*k);
//     merkle_tree<scalar_t> mt(logk+1, k*2);

//     commit_prover<scalar_t> comm_p(logk*2);
//     commit_verifier<scalar_t> comm_v(logk*2);

//     logup_protocol(p, v, p_data, q_data, logn);

//     size_t type = 1;   // type=0 sumcheck commit   type=1 logup commit
//     if(flag == 0){
//         comm_p.read_data(p_data, v.r_n, type);
//     }else{
//         libstl::vector<scalar_t> data;
//         new (&data) libstl::vector<scalar_t>(2*n);
//         total_num = n;
//         thread_num = 32;
//         block_num = total_num / thread_num;
//         if(block_num == 0){
//             block_num = 1;
//             thread_num = total_num;
//         }
//         gpu_cal_data<<<block_num, thread_num>>>(data.gv, p_data.gv, total_num);
//         scalar_t *rr;
//         cudaMalloc((void**)&rr, logk * 2 * sizeof(scalar_t));
//         gpu_cal_random<<<1,logk * 2>>>(rr, v.r_n);
//         comm_p.read_data_logup(data, rr, type);

//         data.free();
//         cudaFree(rr);
//         rr = nullptr;
//     }
//     // comm_p.read_data(p_data, v.r_n, type);
//     comm_p.commit(linear_encode, mt);
//     libstl::vector<scalar_t> gamma0 = comm_v.gen_gamma0();
//     comm_p.read_gamma0_and_cal(gamma0);
//     comm_v.eval(linear_encode, mt, comm_p.C1, comm_p.C1_trans, comm_p.C2_trans, comm_p.c_gamma0, comm_p.c_1, comm_p.y_gamma0, comm_p.y_1, comm_p.r0, comm_p.r1, comm_p.Root_idx);

//     v.final_check_p(comm_v.y);

//     if(flag == 0){
//         comm_p.read_data(q_data, v.r_n, type);
//     }else{
//         libstl::vector<scalar_t> data;
//         new (&data) libstl::vector<scalar_t>(2*n);
//         total_num = n;
//         thread_num = 32;
//         block_num = total_num / thread_num;
//         if(block_num == 0){
//             block_num = 1;
//             thread_num = total_num;
//         }
//         gpu_cal_data<<<block_num, thread_num>>>(data.gv, q_data.gv, total_num);
//         scalar_t *rr;
//         cudaMalloc((void**)&rr, logk * 2 * sizeof(scalar_t));
//         gpu_cal_random<<<1,logk * 2>>>(rr, v.r_n);
//         comm_p.read_data_logup(data, rr, type);

//         data.free();
//         cudaFree(rr);
//         rr = nullptr;
//     }
//     // comm_p.read_data(q_data, v.r_n, type);
//     comm_p.commit(linear_encode, mt);
//     gamma0 = comm_v.gen_gamma0();
//     comm_p.read_gamma0_and_cal(gamma0);
//     comm_v.eval(linear_encode, mt, comm_p.C1, comm_p.C1_trans, comm_p.C2_trans, comm_p.c_gamma0, comm_p.c_1, comm_p.y_gamma0, comm_p.y_1, comm_p.r0, comm_p.r1, comm_p.Root_idx);

//     v.final_check_q(comm_v.y);

//     p.free();
//     v.free();
//     linear_encode.free();
//     mt.free();
//     comm_v.free();
//     comm_p.free();

//     p_data.free();
//     q_data.free();
//     cudaFree(H);
//     H = nullptr;

//     return 1;
    

    
// }
