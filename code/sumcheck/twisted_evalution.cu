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

template<typename FieldT> 
__global__ void init_FieldT_1(FieldT *data, uint32_t num){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if(tid < 1){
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
__global__ void test0_0(FieldT *data){
    printf("--------------------------\n");
    printf("%lu\n", data[0]);
    printf("%lu\n", data[1]);
    printf("%lu\n", data[0]+data[1]);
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

template<typename FieldT> 
__global__ void create_B(libstl::vector<FieldT>* B, size_t u, FieldT *beta){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if(tid < u){
        FieldT base = beta[0];
        size_t exp = tid;
        FieldT res = FieldT::one();
        while(exp > 0){
            if(exp & 1){
                res = res * base;
            }
            base = base * base;
            exp >>= 1;
        }
        (*B)[tid] = res;
    }else{
        (*B)[tid] = FieldT::zero();
    }
}

template<typename FieldT> 
__global__ void create_B_prefix(libstl::vector<FieldT>* B, size_t u, FieldT *beta){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t tid = threadIdx.x;
    const size_t BLOCK_SIZE = 128;
    // constexpr size_t BLOCK_SIZE = blockDim.x;
    size_t bid = blockIdx.x;

    FieldT res = FieldT::one();

    __shared__ FieldT smem[BLOCK_SIZE*2];
    smem[tid] = beta[0];
    __syncthreads();

    size_t offset1 = 0;
    size_t offset2 = BLOCK_SIZE;

    for (int stride = 1; stride < BLOCK_SIZE; stride <<= 1) {
        // if (tid >= stride) {
        //     FieldT tmp = smem[tid - stride] * smem[tid];
        //     smem[tid] = tmp;
        // }
        if (tid >= stride) {
            FieldT tmp = smem[tid - stride + offset1] * smem[tid + offset1];
            smem[tid + offset2] = tmp;
        }else{
            FieldT tmp = smem[tid + offset1];
            smem[tid + offset2] = tmp;
        }
        size_t tmp = offset1;
        offset1 = offset2;
        offset2 = tmp;
        __syncthreads();
    }

    if(tid == 0){
        res = FieldT::one();
    }else if(idx < u){
        res = res * smem[offset1+tid-1];
    }else{
        res = FieldT::zero();
    }
    __syncthreads();

    // size_t block_num = gridDim.x;
    // if(idx == 0){
    //     printf("block_num=%d\n", block_num);
    // }


    while(bid > 0){
        FieldT b = smem[offset1+BLOCK_SIZE-1];
        smem[tid] = b;
        __syncthreads();
        offset1 = 0;
        offset2 = BLOCK_SIZE;

        for (int stride = 1; stride < BLOCK_SIZE; stride <<= 1) {
            if (tid >= stride) {
                FieldT tmp = smem[tid - stride + offset1] * smem[tid + offset1];
                smem[tid + offset2] = tmp;
            }else{
                FieldT tmp = smem[tid + offset1];
                smem[tid + offset2] = tmp;
            }
            size_t tmp = offset1;
            offset1 = offset2;
            offset2 = tmp;
            __syncthreads();
        }

        if(idx == 0){
            res = FieldT::one();
        }else if(idx < u){
            size_t inner_bid = bid % BLOCK_SIZE;
            if(inner_bid == 0){
                res = res;
            }else{
                res = res * smem[offset1+inner_bid-1];
            }
        }else{
            res = FieldT::zero();
        }
        __syncthreads();

        bid /= BLOCK_SIZE;
    }
    
    (*B)[idx] = res;

}

// template<typename FieldT> 
// __global__ void create_B_prefix(libstl::vector<FieldT>* B, size_t u, FieldT *beta){
//     size_t id = blockIdx.x * blockDim.x + threadIdx.x;
//     // if(id == 100){
//     //     printf("u=%lu\n", u);
//     // }
//     size_t tid = threadIdx.x;

//     // size_t BLOCK_SIZE = blockDim.x;  // 1024
//     const size_t BLOCK_SIZE = 1024;
    
//     size_t bid = blockIdx.x;
//     // extern __shared__ FieldT buf0[];
//     // extern __shared__ FieldT buf1[];

//     __shared__ FieldT buf0[BLOCK_SIZE];
//     __shared__ FieldT buf1[BLOCK_SIZE];

//     FieldT *src = buf0;
//     FieldT *dst = buf1;
//     // FieldT *src = reinterpret_cast<FieldT*>(buf0);
//     // FieldT *dst = reinterpret_cast<FieldT*>(buf1);
//     // 初始化
//     if(tid < u){
//         // if(tid == 0){
//         //     src[tid] = FieldT::one();
//         // }else{
//         //     src[tid] = beta[0];
//         // }
//         // if(id == 0){
//         //     printf("u=%d\n", u);
//         // }
//         src[tid] = beta[0];
//         __syncthreads();
        
//         for (int stride = 1; stride < BLOCK_SIZE; stride <<= 1) {
//             if (tid >= stride) {
//                 // if(tid == stride){
//                 //     printf("%lu\n", src[tid - stride] * src[tid]);
//                 FieldT tmp = src[tid - stride] * src[tid];
//                 dst[tid] = tmp;
//                 // }
//                 // dst[tid] = src[tid - stride] * src[tid];
//             } else {
//                 FieldT tmp = src[tid];
//                 dst[tid] = tmp;
//                 // dst[tid] = src[tid];
//             }
            
//             __syncthreads();

//             // FieldT *temp = src;
//             // src = dst;
//             // dst = temp;
            
//             // Field* temp = reinterpret_cast<FieldT*>(src);
//             // src = reinterpret_cast<FieldT*>(dst);
//             // dst = reinterpret_cast<FieldT*>(temp);
//         }
//         if(tid == 0){
//             (*B)[tid] = FieldT::one();
//         }else{
//             (*B)[tid] = src[tid-1];
//         }
//     }else{
//         (*B)[tid] = FieldT::zero();
//     }



// }

/* 计算函数H */ 
template<typename FieldT> 
__global__ void cal_mul(libstl::vector<FieldT>* dst, libstl::vector<FieldT>* src1, libstl::vector<FieldT>* src2){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    (*dst)[idx] = (*src1)[idx] * (*src2)[idx];
    // if(idx < num){
    //     (*dst)[idx] = FieldT::zero();
    // }else{
    //     (*dst)[idx] = (*src1)[idx] * (*src2)[idx];
    // }
}

template<typename FieldT> 
void cal_H(FieldT *H, libstl::vector<FieldT> V, libstl::vector<FieldT> B, size_t logn, size_t u){
    // logn -= 1;
    size_t n = 1 << logn;
    libstl::vector<FieldT> mul_tmp;
    new (&mul_tmp) libstl::vector<scalar_t>(n);
    size_t total_num = n;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    cal_mul<<<block_num, thread_num>>>(mul_tmp.gv, V.gv, B.gv);
    // test1<<<1,1>>>(mul_tmp.gv);
    size_t sum_bytes;
    void* sum_storage = libstl::alg_sum(H, mul_tmp, sum_bytes);
    libstl::alg_sum(H, mul_tmp, sum_storage, sum_bytes);
    // test0<<<1,1>>>(H);

}

template<typename FieldT> 
void cal_H(FieldT *H, libstl::vector<FieldT> V, size_t logn){
    size_t sum_bytes;
    void* sum_storage = libstl::alg_sum(H, V, sum_bytes);
    libstl::alg_sum(H, V, sum_storage, sum_bytes);

}

#include "verifier/sumcheck_verifier.cuh"
#include "prover/sumcheck_prover.cuh"

#include "../batch_commit/merkle_tree/merkle_tree.cuh" 
#include "../batch_commit/linear_encode/linear_encode.cuh" 

#include "/data2/cyx/verfcnn/code/pipeline/pipeline_commit/pipeline_linear_encode/pipeline_linear_encode.cuh"
#include "/data2/cyx/verfcnn/code/pipeline/pipeline_commit/pipeline_merkle_tree/pipeline_merkle_tree.cuh"

#include "../batch_commit/commit_prover/commit_prover.cuh"
#include "../batch_commit/commit_verifier/commit_verifier.cuh"

int main(){
    int device_id = 1;
    cudaDeviceProp prop;
    cudaError_t error = cudaGetDeviceProperties(&prop, device_id);
    error = cudaSetDevice(device_id);

    size_t logn = 17;
    size_t u = 1 << logn;
    // u -= 10;
    size_t n = 1 << logn;

    size_t total_num = n;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    } 

    // 生成数据V
    libstl::vector<scalar_t> V;
    new (&V) libstl::vector<scalar_t>(n);
    create_V<<<block_num, thread_num>>>(V.gv);
    // test1<<<1,1>>>(V.gv);

    // 生成数据B
    scalar_t *beta;
    cudaMalloc((void**)&beta, 1 * sizeof(scalar_t));
    init_FieldT<<<1,1>>>(beta, 2);

    total_num = n;
    thread_num = 128;
    block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    } 

    // 以下可以进行结果验证
    // libstl::vector<scalar_t> B;
    // new (&B) libstl::vector<scalar_t>(n);
    // create_B<<<block_num, thread_num>>>(B.gv, u, beta);

    // libstl::vector<scalar_t> B_prefix;
    // new (&B_prefix) libstl::vector<scalar_t>(n);
    // create_B_prefix<<<block_num, thread_num>>>(B_prefix.gv, u, beta);
    // test2<<<1,1>>>(B.gv, B_prefix.gv);  

    libstl::vector<scalar_t> B;
    new (&B) libstl::vector<scalar_t>(n);
    create_B_prefix<<<block_num, thread_num>>>(B.gv, u, beta);
    // create_B<<<block_num, thread_num>>>(B.gv, u, beta);

    // 计算一开始的结果H
    scalar_t *H;
    cudaMalloc((void**)&H, 1 * sizeof(scalar_t));
    init_FieldT<<<1,1>>>(H, 0);
    cal_H(H, V, B, logn, u);
    // test0<<<1,1>>>(H);

    size_t logk = logn / 2;
    size_t flag = 0;
    if(logn % 2 == 1){
        logk += 1;
        flag = 1;
    }
    size_t k = 1 << logk;

    double target_distance = 0.07;
    size_t n0 = (size_t) (1.0 / target_distance) - 1;   
    double alpha = 0.238, r_mat = 1.72;   
    size_t cn = 10, dn = 20;   

    // linear_encode<scalar_t> linear_encode(k, n0, alpha, r_mat, cn, dn, 2*k);
    // merkle_tree<scalar_t> mt(logk+1, k*2);
    // // commit_prover<scalar_t> comm_p(logn);
    // // commit_verifier<scalar_t> comm_v(logn);
    // commit_prover<scalar_t> comm_p(logk*2);
    // commit_verifier<scalar_t> comm_v(logk*2);

    // // 定义prover和verifier
    // sumcheck_prover<scalar_t> p(logn, u);
    // sumcheck_verifier<scalar_t> v(logn, u);

    // v.read_H(H);
    // total_num = n;
    // v.read_VB(V, B, total_num);
    // p.read_VB(V, B, total_num);

    cudaEvent_t     start, stop;
    float   elapsedTime;
    cudaEventCreate( &start );
    cudaEventCreate( &stop );
    cudaEventRecord(start, 0);
    int count = 1;
    for(int c=0;c<count;c++){
        create_B_prefix<<<block_num, thread_num>>>(B.gv, u, beta);
        pipeline_linear_encode<scalar_t> linear_encode(k, n0, alpha, r_mat, cn, dn, 2*k);
        pipeline_merkle_tree<scalar_t> mt(logk+1, k*2);
        // commit_prover<scalar_t> comm_p(logn);
        // commit_verifier<scalar_t> comm_v(logn);
        commit_prover<scalar_t> comm_p(logk*2);
        commit_verifier<scalar_t> comm_v(logk*2);

        // 定义prover和verifier
        sumcheck_prover<scalar_t> p(logn, u);
        sumcheck_verifier<scalar_t> v(logn, u);

        v.read_H(H);
        total_num = n;
        v.read_VB(V, B, total_num);
        p.read_VB(V, B, total_num);
        // 进行sumcheck
        v.set_idx();
        for(int i=0;i<logn;i++){
            scalar_t *rv = v.gen_random_value();
            scalar_t *res = p.cal_poly(rv, logn-i);
            v.check(res);
            // test0<<<1,1>>>(res);

        }



        size_t type = 0;   // type=0 sumcheck commit   type=1 logup commit
        // comm_p.read_data(V, v.gpu_random_value, type);
        if(flag == 0){
            comm_p.read_data(V, v.gpu_random_value, type);
        }else{
            libstl::vector<scalar_t> V1;
            new (&V1) libstl::vector<scalar_t>(2*n);
            total_num = 2 * n;
            thread_num = 32;
            block_num = total_num / thread_num;
            if(block_num == 0){
                block_num = 1;
                thread_num = total_num;
            } 
            create_V<<<block_num, thread_num>>>(V1.gv);
            // printf("%d\n", (int)(2*n));

            scalar_t *r1;
            cudaMalloc((void**)&r1, (logn+1) * sizeof(scalar_t));
            init_FieldT_1<<<1,logn+1>>>(r1, 2);
            // printf("%d\n", (int)(logn+1));
            comm_p.read_data(V1, r1, type);

            // V1.free();
            // cudaFree(r1);
            // r1 = nullptr;

        }
        comm_p.commit(linear_encode, mt);
        libstl::vector<scalar_t> gamma0 = comm_v.gen_gamma0();
        comm_p.read_gamma0_and_cal(gamma0);
        comm_v.eval(linear_encode, mt, comm_p.C1, comm_p.C1_trans, comm_p.C2_trans, comm_p.c_gamma0, comm_p.c_1, comm_p.y_gamma0, comm_p.y_1, comm_p.r0, comm_p.r1, comm_p.Root_idx);

        v.final_check(comm_v.y);

        // p.free();
        // v.free();
        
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




// int main(){
//     int device_id = 0;
//     cudaDeviceProp prop;
//     cudaError_t error = cudaGetDeviceProperties(&prop, device_id);
//     error = cudaSetDevice(device_id);

//     // printf("%d\n", int(sizeof(size_t)));
//     // printf("%d\n", int(sizeof(int)));
//     // printf("%d\n", int(sizeof(long)));

//     size_t logn = 20;
//     size_t n = 1 << logn;

//     size_t total_num = n;
//     size_t thread_num = 32;
//     size_t block_num = total_num / thread_num;
//     if(block_num == 0){
//         block_num = 1;
//         thread_num = total_num;
//     } 

//     // 生成数据V
//     libstl::vector<scalar_t> V;
//     new (&V) libstl::vector<scalar_t>(n);
//     create_V<<<block_num, thread_num>>>(V.gv);
 
//     // 计算一开始的结果H
//     scalar_t *H;
//     cudaMalloc((void**)&H, 1 * sizeof(scalar_t));
//     init_FieldT<<<1,1>>>(H, 0);
//     cal_H(H, V, logn);

//     // size_t logk = logn / 2;
//     // size_t flag = 0;
//     // if(logn % 2 == 1){
//     //     logk += 1;
//     //     flag = 1;
//     // }
//     // size_t k = 1 << logk;

//     // double target_distance = 0.07;
//     // size_t n0 = (size_t) (1.0 / target_distance) - 1;   
//     // double alpha = 0.238, r_mat = 1.72;   
//     // size_t cn = 10, dn = 20;   

//     // linear_encode<scalar_t> linear_encode(k, n0, alpha, r_mat, cn, dn, 2*k);
//     // merkle_tree<scalar_t> mt(logk+1, k*2);
//     // // commit_prover<scalar_t> comm_p(logn);
//     // // commit_verifier<scalar_t> comm_v(logn);
//     // commit_prover<scalar_t> comm_p(logk*2);
//     // commit_verifier<scalar_t> comm_v(logk*2);

//     // 定义prover和verifier
//     sumcheck_prover_one<scalar_t> p(logn);
//     sumcheck_verifier_one<scalar_t> v(logn);

//     v.read_H(H);
//     // test0<<<1,1>>>(H);
//     total_num = n;
//     v.read_V(V, total_num);
//     p.read_V(V, total_num);
//     // // 进行sumcheck
//     v.set_idx();
//     scalar_t *rv = v.gen_random_value();


//     cudaEvent_t     start, stop;
//     float   elapsedTime;
//     cudaEventCreate( &start );
//     cudaEventCreate( &stop );
//     cudaEventRecord(start, 0);
//     int count = 10;
//     for(int c=0;c<count;c++){
//         v.set_idx();
//         for(int i=0;i<logn;i++){
//             // scalar_t *rv = v.gen_random_value();
//             scalar_t *res = p.cal_poly(rv, logn-i);
//             // test0_0<<<1,1>>>(res);
//             // v.check(res);
//             // test0<<<1,1>>>(res);

//         }
//     }

//     cudaEventRecord(stop, 0);
//     cudaEventSynchronize( stop );
//     cudaEventElapsedTime( &elapsedTime,start, stop ) ;
//     printf( "Time to generate:  %3.3f ms\n", elapsedTime/count );

//     // size_t type = 0;   // type=0 sumcheck commit   type=1 logup commit
//     // // comm_p.read_data(V, v.gpu_random_value, type);
//     // if(flag == 0){
//     //     comm_p.read_data(V, v.gpu_random_value, type);
//     // }else{
//     //     libstl::vector<scalar_t> V1;
//     //     new (&V1) libstl::vector<scalar_t>(2*n);
//     //     total_num = 2 * n;
//     //     thread_num = 32;
//     //     block_num = total_num / thread_num;
//     //     if(block_num == 0){
//     //         block_num = 1;
//     //         thread_num = total_num;
//     //     } 
//     //     create_V<<<block_num, thread_num>>>(V1.gv);
//     //     // printf("%d\n", (int)(2*n));

//     //     scalar_t *r1;
//     //     cudaMalloc((void**)&r1, (logn+1) * sizeof(scalar_t));
//     //     init_FieldT_1<<<1,logn+1>>>(r1, 2);
//     //     // printf("%d\n", (int)(logn+1));
//     //     comm_p.read_data(V1, r1, type);

//     //     V1.free();
//     //     cudaFree(r1);
//     //     r1 = nullptr;

//     // }
//     // comm_p.commit(linear_encode, mt);
//     // libstl::vector<scalar_t> gamma0 = comm_v.gen_gamma0();
//     // comm_p.read_gamma0_and_cal(gamma0);
//     // comm_v.eval(linear_encode, mt, comm_p.C1, comm_p.C1_trans, comm_p.C2_trans, comm_p.c_gamma0, comm_p.c_1, comm_p.y_gamma0, comm_p.y_1, comm_p.r0, comm_p.r1, comm_p.Root_idx);

//     // v.final_check(comm_v.y);

//     // p.free();
//     // v.free();
    
//     // linear_encode.free();
//     // mt.free();
//     // comm_p.free();
//     // comm_v.free();




//     cudaDeviceReset();
// }


/*  python api     */


template<typename FieldT> 
__global__ void gpu_read_relu_data_from_torchtensor(libstl::vector<FieldT> *dst, long *x, long *y, long *z, size_t total_num){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx <total_num){
        long tmp = x[idx] - y[idx] - z[idx];
        if(tmp >= 0){
            (*dst)[idx] = FieldT::from((size_t)(tmp));
        }else{
            (*dst)[idx] = FieldT::zero() - FieldT::from((size_t)(-tmp));
        }
    }
}

// int zk_relu_sumcheck_prove(
//     torch::Tensor x,
//     torch::Tensor y,
//     torch::Tensor z,
//     int lognn,
//     int device
// ){
   
//     TORCH_CHECK(x.is_cuda(), "Tensor x must be a CUDA tensor");
//     TORCH_CHECK(y.is_cuda(), "Tensor x must be a CUDA tensor");
//     TORCH_CHECK(z.is_cuda(), "Tensor x must be a CUDA tensor");

//     cudaDeviceProp prop;
//     cudaError_t error = cudaGetDeviceProperties(&prop, device);
//     error = cudaSetDevice(device);

//     size_t logn = (size_t)(lognn);
//     size_t n = 1 << logn;

//     size_t total_num = n;
//     size_t thread_num = 32;
//     size_t block_num = total_num / thread_num;
//     if(block_num == 0){
//         block_num = 1;
//         thread_num = total_num;
//     } 

//     // 生成数据V
//     libstl::vector<scalar_t> V;
//     new (&V) libstl::vector<scalar_t>(n);
//     // create_V<<<block_num, thread_num>>>(V.gv);
//     gpu_read_relu_data_from_torchtensor<<<block_num, thread_num>>>(V.gv, x.data_ptr<long>(), y.data_ptr<long>(), z.data_ptr<long>(), total_num);
 
//     // 计算一开始的结果H
//     scalar_t *H;
//     cudaMalloc((void**)&H, 1 * sizeof(scalar_t));
//     init_FieldT<<<1,1>>>(H, 0);
//     // cal_H(H, V, logn);

//     size_t logk = logn / 2;
//     size_t flag = 0;
//     if(logn % 2 == 1){
//         logk += 1;
//         flag = 1;
//     }
//     size_t k = 1 << logk;

//     double target_distance = 0.07;
//     size_t n0 = (size_t) (1.0 / target_distance) - 1;   
//     double alpha = 0.238, r_mat = 1.72;   
//     size_t cn = 10, dn = 20;   

//     linear_encode<scalar_t> linear_encode(k, n0, alpha, r_mat, cn, dn, 2*k);
//     merkle_tree<scalar_t> mt(logk+1, k*2);
//     // commit_prover<scalar_t> comm_p(logn);
//     // commit_verifier<scalar_t> comm_v(logn);
//     commit_prover<scalar_t> comm_p(logk*2);
//     commit_verifier<scalar_t> comm_v(logk*2);

//     // 定义prover和verifier
//     sumcheck_prover_one<scalar_t> p(logn);
//     sumcheck_verifier_one<scalar_t> v(logn);

//     v.read_H(H);
//     // test0<<<1,1>>>(H);
//     total_num = n;
//     v.read_V(V, total_num);
//     p.read_V(V, total_num);
//     // // 进行sumcheck
//     v.set_idx();
//     for(int i=0;i<logn;i++){
//         scalar_t *rv = v.gen_random_value();
//         scalar_t *res = p.cal_poly(rv, logn-i);
//         // test0_0<<<1,1>>>(res);
//         v.check(res);
//         // test0<<<1,1>>>(res);

//     }


//     size_t type = 0;   // type=0 sumcheck commit   type=1 logup commit
//     // comm_p.read_data(V, v.gpu_random_value, type);
//     if(flag == 0){
//         comm_p.read_data(V, v.gpu_random_value, type);
//     }else{
//         libstl::vector<scalar_t> V1;
//         new (&V1) libstl::vector<scalar_t>(2*n);
//         total_num = 2 * n;
//         thread_num = 32;
//         block_num = total_num / thread_num;
//         if(block_num == 0){
//             block_num = 1;
//             thread_num = total_num;
//         } 
//         create_V<<<block_num, thread_num>>>(V1.gv);
//         // printf("%d\n", (int)(2*n));

//         scalar_t *r1;
//         cudaMalloc((void**)&r1, (logn+1) * sizeof(scalar_t));
//         init_FieldT_1<<<1,logn+1>>>(r1, 2);
//         // printf("%d\n", (int)(logn+1));
//         comm_p.read_data(V1, r1, type);

//         V1.free();
//         cudaFree(r1);
//         r1 = nullptr;

//     }
//     comm_p.commit(linear_encode, mt);
//     libstl::vector<scalar_t> gamma0 = comm_v.gen_gamma0();
//     comm_p.read_gamma0_and_cal(gamma0);
//     comm_v.eval(linear_encode, mt, comm_p.C1, comm_p.C1_trans, comm_p.C2_trans, comm_p.c_gamma0, comm_p.c_1, comm_p.y_gamma0, comm_p.y_1, comm_p.r0, comm_p.r1, comm_p.Root_idx);

//     v.final_check(comm_v.y);

//     p.free();
//     v.free();
    
//     linear_encode.free();
//     mt.free();
//     comm_p.free();
//     comm_v.free();

//     V.free();
//     cudaFree(H);
//     H = nullptr;

//     // cudaDeviceReset();

//     return 1;
// }


