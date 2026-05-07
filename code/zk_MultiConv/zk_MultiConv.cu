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


/* 测试函数 */
__global__ void test(){
    printf("--------------------------\n");
}

template<typename FieldT> 
__global__ void test0(FieldT *data){
    printf("--------------------------\n");
    printf("%lu\n", data[0]);
    // printf("%lu\n", data[1]);
    // printf("%lu\n", data[2]);
}

template<typename FieldT> 
__global__ void test0_0(FieldT *data, size_t num){
    printf("--------------------------\n");
    for(int i=0;i<num;i++){
        printf("%lu\n", data[i]);
    }
}



template<typename FieldT> 
__global__ void test1(libstl::vector<FieldT>* data){
    printf("--------------------------\n");
    for(int i=0;i<64;i++){
        printf("%lu\n", (*data)[i]);
    }
    // printf("%lu\n", (*data)[0]);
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


template<typename FieldT> 
__global__ void test5(libstl::vector<FieldT>* data){
    printf("--------------------------\n");
    FieldT one = FieldT::from(1);
    FieldT two = FieldT::from(2);
    FieldT two_inv = FieldT::inverse(two);
    one = one * two_inv;
    one = one * two; 
    printf("%lu\n", one);
}


/* 初始化函数 */
template<typename FieldT> 
__global__ void init_FieldT(FieldT *data, uint32_t num){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    // data[tid] = FieldT::zero();
    data[tid] = FieldT::from(num);
}

/* 创建函数 */
template<typename FieldT> 
__global__ void create_V(libstl::vector<FieldT>* V){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    (*V)[tid] = FieldT::from(tid);
    // (*V)[tid] = FieldT::from(1);
}


/* 计算函数 */
size_t cal_power(size_t n){
    size_t power = 0;
    while(n > 1){
        power += 1;
        n >>= 1;
    }
    return power;
}


// X : c N
// W : d c K
// Y : d (N + K - 1)
template<typename FieldT> 
__global__ void cal_Y(libstl::vector<FieldT>* X, libstl::vector<FieldT>* W, libstl::vector<FieldT>* Y, size_t c, size_t d, size_t N, size_t K){
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= (N + K - 1) * d){
        (*Y)[idx] = FieldT::zero();
        // printf("1111\n");
        return ;
    }
    int d_idx = idx / (N + K - 1);
    int d_inner = idx % (N + K - 1);
    FieldT res = FieldT::zero();
    for(int i=0;i<c;i++){
        for(int j=0;j<K;j++){
            if(d_inner - j >= 0 && d_inner - j < N){
                // int w_idx = d_idx * c * K + i * K + K - 1 - j;
                int w_idx = d_idx * c * K + i * K + j;
                int x_idx = i * N + d_inner - j;
                res = res + (*W)[w_idx] * (*X)[x_idx];
            }
        }
    }
    (*Y)[idx] = res;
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
    // if(idx == 32){
    //     printf("%lu\n", res);
    // }
    
    (*B)[idx] = res;

}


template<typename FieldT> 
__global__ void cal_mul(libstl::vector<FieldT>* dst, libstl::vector<FieldT>* src1, libstl::vector<FieldT>* src2){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    (*dst)[idx] = (*src1)[idx] * (*src2)[idx];
}

template<typename FieldT> 
__global__ void gpu_update_Y(libstl::vector<FieldT> *Y, FieldT* rd, size_t i, size_t total_num){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t offset = total_num;
    if(idx < offset){
        FieldT y0 = (*Y)[idx];
        FieldT y1 = (*Y)[idx + offset];
        FieldT r = rd[i];
        (*Y)[idx] = (y1 - y0)*r + y0;
    }
}


template<typename FieldT> 
__global__ void gpu_pad_Y(libstl::vector<FieldT> *Y, size_t num){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= num){
        (*Y)[idx] = FieldT::zero();
    }
}

// template<typename FieldT> 
// __global__ void gpu_sample_cal_sum(libstl::vector<FieldT> *Y, size_t num){
//     FieldT res = FieldT::zero();
//     for(int i=0;i<num;i++){
//         res = res +  (*Y)[i];
//     }
//     printf("%lu\n", res);
// }


template<typename FieldT> 
void update_Y(libstl::vector<FieldT> Y, FieldT* rd, size_t d, size_t logd, size_t N, size_t K){ 
    size_t total_num = (N + K - 1) * d / 2;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    if(total_num % thread_num != 0){
        block_num += 1;
    }
    for(int i=0;i<logd;i++){
        // printf("%d\n", total_num);
        gpu_update_Y<<<block_num,thread_num>>>(Y.gv, rd, i, total_num);
        total_num >>= 1;
        block_num = total_num / thread_num;
        if(total_num % thread_num != 0){
            block_num += 1;
        }
    }

    total_num = 2 * N;
    thread_num = 32;
    block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    gpu_pad_Y<<<block_num, thread_num>>>(Y.gv, N + K - 1);
    // gpu_sample_cal_sum<<<1,1>>>(Y.gv, N + K - 1);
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


template<typename FieldT> 
__global__ void gpu_cal_data(libstl::vector<FieldT> *dst, libstl::vector<FieldT> *src, size_t total_num){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < total_num){
        (*dst)[idx] = (*src)[idx];
    }
}



#include "conv_verifier/conv_verifier.cuh"
#include "conv_prover/conv_prover.cuh"

#include "../sumcheck/prover/sumcheck_prover.cuh"
#include "../sumcheck/verifier/sumcheck_verifier.cuh"

#include "../batch_commit/merkle_tree/merkle_tree.cuh" 
#include "../batch_commit/linear_encode/linear_encode.cuh" 

#include "/data2/cyx/verfcnn/code/pipeline/pipeline_commit/pipeline_linear_encode/pipeline_linear_encode.cuh"
#include "/data2/cyx/verfcnn/code/pipeline/pipeline_commit/pipeline_merkle_tree/pipeline_merkle_tree.cuh"

#include "../batch_commit/commit_prover/commit_prover.cuh"
#include "../batch_commit/commit_verifier/commit_verifier.cuh"


int main(){
    // int num_devices;
    // cudaGetDeviceCount(&num_devices);
    // printf("Total GPUs available: %d\n", num_devices);

    int device_id = 1;
    cudaDeviceProp prop;
    cudaError_t error = cudaGetDeviceProperties(&prop, device_id);
    error = cudaSetDevice(device_id);

    size_t n = 16;
    size_t m = 4;
    size_t c = 512;
    size_t d = 512;

    size_t logn = cal_power(n);
    size_t logm = cal_power(m);
    size_t logc = cal_power(c);
    size_t logd = cal_power(d);

    // printf("%d %d %d %d\n", logn, logm, logc, logd);

    size_t N = n * n;
    size_t K = n * m;
    size_t u = N + K - 1;

    size_t logN = cal_power(N);
    size_t logK = cal_power(K);

    size_t total_num = N * c;
    size_t thread_num = 32;
    size_t block_num = total_num/thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    libstl::vector<scalar_t> X;
    new (&X) libstl::vector<scalar_t>(N * c);
    create_V<<<block_num, thread_num>>>(X.gv);

    total_num = K * c * d;
    thread_num = 32;
    block_num = total_num/thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    libstl::vector<scalar_t> W;
    new (&W) libstl::vector<scalar_t>(K * c * d);
    create_V<<<block_num, thread_num>>>(W.gv);

    total_num = (N + K - 1) * d;
    thread_num = 32;
    block_num = total_num/thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    if(total_num % thread_num != 0){
        block_num += 1;
    }
    libstl::vector<scalar_t> Y;
    new (&Y) libstl::vector<scalar_t>((N + K - 1) * d);
    create_V<<<block_num, thread_num>>>(Y.gv);
    // cal_Y<<<block_num, thread_num>>>(X.gv, W.gv, Y.gv, c, d, N, K);
    // test1<<<1,1>>>(Y.gv);
    // test5<<<1,1>>>(Y.gv);

    double target_distance = 0.07;
    size_t n0 = (size_t) (1.0 / target_distance) - 1;   
    double alpha = 0.238, r_mat = 1.72;   
    size_t cn = 10, dn = 20; 

    cudaEvent_t     start, stop;
    float   elapsedTime;
    cudaEventCreate( &start );
    cudaEventCreate( &stop );
    cudaEventRecord(start, 0);
    int count = 2;
    for(int i=0;i<count;i++){
        // 生成数据B
        scalar_t *beta;
        cudaMalloc((void**)&beta, 1 * sizeof(scalar_t));
        init_FieldT<<<1,1>>>(beta, 2);

        total_num = N*2;
        thread_num = 128;
        block_num = total_num/thread_num;
        if(block_num == 0){
            block_num = 1;
            thread_num = total_num;
        }
        libstl::vector<scalar_t> B;
        new (&B) libstl::vector<scalar_t>(N*2);
        create_B_prefix<<<block_num, thread_num>>>(B.gv, N*2, beta);
        // create_B<<<block_num, thread_num>>>(B.gv, u, beta);
        // test1<<<1,1>>>(B.gv);

        conv_prover<scalar_t> p(c,d,N,K,u);
        conv_verifier<scalar_t> v(c,d,N,K,u);

        p.read_data(X,W,B);

        // zk MultiConv协议内容
        scalar_t *rd = v.gen_rd();
        p.get_rd(rd);
        update_Y(Y, rd, d, logd, N, K);

        scalar_t *S_XW = p.cal_S_XW();
        // test0<<<1,1>>>(S_XW);
        v.get_S_XW(S_XW);

        // (1)
        sumcheck_prover<scalar_t> p0(logc, c);
        sumcheck_verifier<scalar_t> v0(logc, c);
        // sumcheck_prover<scalar_t> p0(logN+1, 2*N);
        // sumcheck_verifier<scalar_t> v0(logN+1, 2*N);

        size_t flag = 0;
        size_t logk = logc / 2;
        if(logc % 2 == 1){
            logk += 1;
            flag = 1;
        }
        size_t k = 1 << logk;
        pipeline_linear_encode<scalar_t> linear_encode0(k, n0, alpha, r_mat, cn, dn, 2*k);
        pipeline_merkle_tree<scalar_t> mt0(logk+1, k*2);
        commit_prover<scalar_t> comm_p0(logk*2);
        commit_verifier<scalar_t> comm_v0(logk*2);

        v0.read_H(S_XW);
        v0.read_VB(p.X_c[1-p.flag_x], p.W_c[1-p.flag_w], c);
        p0.read_VB(p.X_c[1-p.flag_x], p.W_c[1-p.flag_w], c);
        v0.set_idx();
        for(int i=0;i<logc;i++){
            scalar_t *rv = v0.gen_random_value();

            p.updata_X(rv);
            p.updata_W(rv);

            scalar_t *res = p0.cal_poly(rv, logc-i);
            v0.check(res);
        }
        // check todo
        size_t type = 0;   // type=0 sumcheck commit   type=1 logup commit
        if(flag == 0){
            comm_p0.read_data(p.X_c[1-p.flag_x], v0.gpu_random_value, type);
        }else{
            libstl::vector<scalar_t> data;
            new (&data) libstl::vector<scalar_t>(2*c);
            total_num = c;
            thread_num = 32;
            block_num = total_num / thread_num;
            if(block_num == 0){
                block_num = 1;
                thread_num = total_num;
            }
            gpu_cal_data<<<block_num, thread_num>>>(data.gv, p.X_c[1-p.flag_x].gv, total_num);
            scalar_t *rr;
            cudaMalloc((void**)&rr, logk * 2 * sizeof(scalar_t));
            gpu_cal_random<<<1,logk * 2>>>(rr, v0.gpu_random_value);
            comm_p0.read_data(data, rr, type);

            // data.free();
            // cudaFree(rr);
            // rr = nullptr;

        }
        comm_p0.commit(linear_encode0, mt0);
        libstl::vector<scalar_t> gamma0 = comm_v0.gen_gamma0();
        comm_p0.read_gamma0_and_cal(gamma0);
        comm_v0.eval(linear_encode0, mt0, comm_p0.C1, comm_p0.C1_trans, comm_p0.C2_trans, comm_p0.c_gamma0, comm_p0.c_1, comm_p0.y_gamma0, comm_p0.y_1, comm_p0.r0, comm_p0.r1, comm_p0.Root_idx);

        libstl::vector<scalar_t> res1;
        new (&res1) libstl::vector<scalar_t>(1);
        gpu_read_data<<<1,1>>>(comm_v0.y.gv, res1.gv, 1);

        if(flag == 0){
            comm_p0.read_data(p.W_c[1-p.flag_w], v0.gpu_random_value, type);
        }else{
            libstl::vector<scalar_t> data;
            new (&data) libstl::vector<scalar_t>(2*c);
            total_num = c;
            thread_num = 32;
            block_num = total_num / thread_num;
            if(block_num == 0){
                block_num = 1;
                thread_num = total_num;
            }
            gpu_cal_data<<<block_num, thread_num>>>(data.gv, p.W_c[1-p.flag_w].gv, total_num);
            scalar_t *rr;
            cudaMalloc((void**)&rr, logk * 2 * sizeof(scalar_t));
            gpu_cal_random<<<1,logk * 2>>>(rr, v0.gpu_random_value);
            comm_p0.read_data(data, rr, type);

            // data.free();
            // cudaFree(rr);
            // rr = nullptr;

        }
        // comm_p0.read_data(p.W_c[1-p.flag_w], v0.gpu_random_value, type);
        comm_p0.commit(linear_encode0, mt0);
        gamma0 = comm_v0.gen_gamma0();
        comm_p0.read_gamma0_and_cal(gamma0);
        comm_v0.eval(linear_encode0, mt0, comm_p0.C1, comm_p0.C1_trans, comm_p0.C2_trans, comm_p0.c_gamma0, comm_p0.c_1, comm_p0.y_gamma0, comm_p0.y_1, comm_p0.r0, comm_p0.r1, comm_p0.Root_idx);

        v0.final_check_1(res1, comm_v0.y);
        // test1<<<1,1>>>(comm_v0.y.gv);

        // res1.free();
        
        libstl::vector<scalar_t> tmp_B;
        new (&tmp_B) libstl::vector<scalar_t>(1);
        gpu_read_data<<<1,1>>>(tmp_B.gv, p0.B.gv);

        // (2)

        sumcheck_prover<scalar_t> p1(logN, N);
        sumcheck_verifier<scalar_t> v1(logN, N);

        flag = 0;
        logk = logN / 2;
        if(logN % 2 == 1){
            logk += 1;
            flag = 1;
        }
        k = 1 << logk;
        pipeline_linear_encode<scalar_t> linear_encode1(k, n0, alpha, r_mat, cn, dn, 2*k);
        pipeline_merkle_tree<scalar_t> mt1(logk+1, k*2);
        commit_prover<scalar_t> comm_p1(logk*2);
        commit_verifier<scalar_t> comm_v1(logk*2);

        v1.read_H(p0.V);
        v1.read_VB(p.X, B, N);
        p1.read_VB(p.X, B, N);
        v1.set_idx();
        for(int i=0;i<logN;i++){
            scalar_t *rv = v1.gen_random_value();
            scalar_t *res = p1.cal_poly(rv, logN-i);
            v1.check(res);
        }
        // check todo
        if(flag == 0){
            comm_p1.read_data(p.X, v1.gpu_random_value, type);
        }else{
            libstl::vector<scalar_t> data;
            new (&data) libstl::vector<scalar_t>(2*N);
            total_num = N;
            thread_num = 32;
            block_num = total_num / thread_num;
            if(block_num == 0){
                block_num = 1;
                thread_num = total_num;
            }
            gpu_cal_data<<<block_num, thread_num>>>(data.gv, p.X.gv, total_num);
            scalar_t *rr;
            cudaMalloc((void**)&rr, logk * 2 * sizeof(scalar_t));
            gpu_cal_random<<<1,logk * 2>>>(rr, v1.gpu_random_value);
            comm_p1.read_data(data, rr, type);

            // data.free();
            // cudaFree(rr);
            // rr = nullptr;

        }
        comm_p1.commit(linear_encode1, mt1);
        gamma0 = comm_v1.gen_gamma0();
        comm_p1.read_gamma0_and_cal(gamma0);
        comm_v1.eval(linear_encode1, mt1, comm_p1.C1, comm_p1.C1_trans, comm_p1.C2_trans, comm_p1.c_gamma0, comm_p1.c_1, comm_p1.y_gamma0, comm_p1.y_1, comm_p1.r0, comm_p1.r1, comm_p1.Root_idx);
        v1.final_check(comm_v1.y);
        // (3)

        sumcheck_prover<scalar_t> p2(logK, K);
        sumcheck_verifier<scalar_t> v2(logK, K);

        flag = 0;
        logk = logK / 2;
        if(logK % 2 == 1){
            logk += 1;
            flag = 1;
        }
        // printf("%d\n", (int)logK);
        k = 1 << logk;
        pipeline_linear_encode<scalar_t> linear_encode2(k, n0, alpha, r_mat, cn, dn, 2*k);
        pipeline_merkle_tree<scalar_t> mt2(logk+1, k*2);
        commit_prover<scalar_t> comm_p2(logk*2);
        commit_verifier<scalar_t> comm_v2(logk*2);
        // v0.read_H(p0.B);
        v2.read_H(tmp_B);
        v2.read_VB(p.W, B, K);
        p2.read_VB(p.W, B, K);
        v2.set_idx();
        for(int i=0;i<logK;i++){
            scalar_t *rv = v2.gen_random_value();
            // test0<<<1,1>>>(rv);
            scalar_t *res = p2.cal_poly(rv, logK-i);
            v2.check(res);
        }
        // printf("%d\n",(int)K);
        // printf("%d\n",(int)logK);
        // check todo
        // comm_p2.read_data(p.W, v2.gpu_random_value, type);
        if(flag == 0){
            comm_p2.read_data(p.W, v2.gpu_random_value, type);
        }else{
            libstl::vector<scalar_t> data;
            new (&data) libstl::vector<scalar_t>(2*K);
            total_num = K;
            thread_num = 32;
            block_num = total_num / thread_num;
            if(block_num == 0){
                block_num = 1;
                thread_num = total_num;
            }
            gpu_cal_data<<<block_num, thread_num>>>(data.gv, p.W.gv, total_num);
            scalar_t *rr;
            cudaMalloc((void**)&rr, logk * 2 * sizeof(scalar_t));
            gpu_cal_random<<<1,logk * 2>>>(rr, v2.gpu_random_value);
            comm_p2.read_data(data, rr, type);

            // data.free();
            // cudaFree(rr);
            // rr = nullptr;

        }
        // test0_0<<<1,1>>>(v0.gpu_random_value);
        comm_p2.commit(linear_encode2, mt2);
        gamma0 = comm_v2.gen_gamma0();
        comm_p2.read_gamma0_and_cal(gamma0);
        comm_v2.eval(linear_encode2, mt2, comm_p2.C1, comm_p2.C1_trans, comm_p2.C2_trans, comm_p2.c_gamma0, comm_p2.c_1, comm_p2.y_gamma0, comm_p2.y_1, comm_p2.r0, comm_p2.r1, comm_p2.Root_idx);
        v2.final_check(comm_v2.y);

        // (4)
        sumcheck_prover<scalar_t> p3(logN+1, 2*N);
        sumcheck_verifier<scalar_t> v3(logN+1, 2*N);

        flag = 0;
        logk = (logN+1) / 2;
        if((logN+1) % 2 == 1){
            logk += 1;
            flag = 1;
        }
        k = 1 << logk;
        pipeline_linear_encode<scalar_t> linear_encode3(k, n0, alpha, r_mat, cn, dn, 2*k);
        pipeline_merkle_tree<scalar_t> mt3(logk+1, k*2);
        commit_prover<scalar_t> comm_p3(logk*2);
        commit_verifier<scalar_t> comm_v3(logk*2);

        // libstl::vector<scalar_t> Y1;
        // new (&Y1) libstl::vector<scalar_t>(2 * N);
        // total_num = 2*N;
        // thread_num = 32;
        // block_num = total_num / thread_num;
        // if(block_num == 0){
        //     block_num = 1;
        //     thread_num = total_num;
        // }
        // create_V<<<block_num, thread_num>>>(Y1.gv);

        v3.read_H(S_XW);
        v3.read_VB(Y, B, 2*N);
        p3.read_VB(Y, B, 2*N);
        v3.set_idx();
        for(int i=0;i<logN+1;i++){
            scalar_t *rv = v3.gen_random_value();
            scalar_t *res = p3.cal_poly(rv, logN+1-i);
            v3.check(res);
        }
        if(flag == 0){
            comm_p3.read_data(Y, v3.gpu_random_value, type);
        }else{
            libstl::vector<scalar_t> data;
            new (&data) libstl::vector<scalar_t>(N*4);
            total_num = N*2;
            thread_num = 32;
            block_num = total_num / thread_num;
            if(block_num == 0){
                block_num = 1;
                thread_num = total_num;
            }
            gpu_cal_data<<<block_num, thread_num>>>(data.gv, Y.gv, total_num);
            // create_V<<<block_num, thread_num>>>(data.gv);
            scalar_t *rr;
            cudaMalloc((void**)&rr, logk * 2 * sizeof(scalar_t));
            gpu_cal_random<<<1,logk * 2>>>(rr, v3.gpu_random_value);
            // test0_0<<<1,1>>>(rr, logk * 2);
            comm_p3.read_data(data, rr, type);

            // data.free();
            // cudaFree(rr);
            // rr = nullptr;

        }
        comm_p3.commit(linear_encode3, mt3);
        gamma0 = comm_v3.gen_gamma0();
        comm_p3.read_gamma0_and_cal(gamma0);
        comm_v3.eval(linear_encode3, mt3, comm_p3.C1, comm_p3.C1_trans, comm_p3.C2_trans, comm_p3.c_gamma0, comm_p3.c_1, comm_p3.y_gamma0, comm_p3.y_1, comm_p3.r0, comm_p3.r1, comm_p3.Root_idx);
        v3.final_check(comm_v3.y);
        // check todo


        // p.free();
        // v.free();

        // p0.free();
        // v0.free();
        // linear_encode0.free();
        // mt0.free();
        // comm_p0.free();
        // comm_v0.free();

        // p1.free();
        // v1.free();
        // linear_encode1.free();
        // mt1.free();
        // comm_p1.free();
        // comm_v1.free();

        // p2.free();
        // v2.free();
        // linear_encode2.free();
        // mt2.free();
        // comm_p2.free();
        // comm_v2.free();

        // p3.free();
        // v3.free();
        // linear_encode3.free();
        // mt3.free();
        // comm_p3.free();
        // comm_v3.free();

        // cudaFree(beta);
        // beta = nullptr;
        // B.free();
        // tmp_B.free();


    }
    


    cudaEventRecord(stop, 0);
    cudaEventSynchronize( stop );
    cudaEventElapsedTime( &elapsedTime,start, stop ) ;
    printf( "Time to generate:  %3.3f ms\n", elapsedTime/count );


    cudaDeviceReset();

}


// // (1)
// sumcheck_prover<scalar_t> p0(logc, c);
// sumcheck_verifier<scalar_t> v0(logc, c);

// v0.read_H(S_XW);
// v0.read_VB(p.X_c[1-p.flag_x], p.W_c[1-p.flag_w]);
// p0.read_VB(p.X_c[1-p.flag_x], p.W_c[1-p.flag_w]);
// for(int i=0;i<logc;i++){
//     scalar_t *rv = v0.gen_random_value();

//     p.updata_X(rv);
//     p.updata_W(rv);

//     scalar_t *res = p0.cal_poly(rv);
//     v0.check(res);
// }
// // check todo


// // (2)

// sumcheck_prover<scalar_t> p1(logN, N);
// sumcheck_verifier<scalar_t> v1(logN, N);

// v1.read_H(p0.V);
// v1.read_VB(p.X, B);
// p1.read_VB(p.X, B);
// for(int i=0;i<logN;i++){
//     scalar_t *rv = v1.gen_random_value();
//     scalar_t *res = p1.cal_poly(rv);
//     v1.check(res);
// }
// // check todo

// // (3)

// sumcheck_prover<scalar_t> p2(logK, K);
// sumcheck_verifier<scalar_t> v2(logK, K);

// v2.read_H(p0.B);
// v2.read_VB(p.W, B);
// p2.read_VB(p.W, B);
// for(int i=0;i<logK;i++){
//     scalar_t *rv = v2.gen_random_value();
//     scalar_t *res = p2.cal_poly(rv);
//     v2.check(res);
// }
// // check todo

// // (4)
// sumcheck_prover<scalar_t> p3(logN+1, 2*N);
// sumcheck_verifier<scalar_t> v3(logN+1, 2*N);

// v3.read_H(S_XW);
// v3.read_VB(Y, B);
// p3.read_VB(Y, B);
// for(int i=0;i<logN+1;i++){
//     scalar_t *rv = v3.gen_random_value();
//     scalar_t *res = p3.cal_poly(rv);
//     v3.check(res);
// }
// // check todo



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

// int zk_multiconv_prove(
//     torch::Tensor x,
//     torch::Tensor w,
//     torch::Tensor y,
//     int nn,
//     int mm, 
//     int cc,
//     int dd,
//     int device
// ){
//     TORCH_CHECK(x.is_cuda(), "Tensor x must be a CUDA tensor");
//     TORCH_CHECK(w.is_cuda(), "Tensor w must be a CUDA tensor");
//     TORCH_CHECK(y.is_cuda(), "Tensor y must be a CUDA tensor");

//     cudaDeviceProp prop;
//     cudaError_t error = cudaGetDeviceProperties(&prop, device);
//     error = cudaSetDevice(device);

//     size_t n = (size_t)nn;
//     size_t m = (size_t)mm;
//     size_t c = (size_t)cc;
//     size_t d = (size_t)dd;

//     size_t logn = cal_power(n);
//     size_t logm = cal_power(m);
//     size_t logc = cal_power(c);
//     size_t logd = cal_power(d);


//     size_t N = n * n;
//     size_t K = n * m;
//     size_t u = N + K - 1;

//     size_t logN = cal_power(N);
//     size_t logK = cal_power(K);

//     size_t total_num = N * c;
//     size_t thread_num = 32;
//     size_t block_num = total_num/thread_num;
//     if(block_num == 0){
//         block_num = 1;
//         thread_num = total_num;
//     }
//     libstl::vector<scalar_t> X;
//     new (&X) libstl::vector<scalar_t>(N * c);
//     // create_V<<<block_num, thread_num>>>(X.gv);
//     gpu_read_data_from_torchtensor<<<block_num, thread_num>>>(X.gv, x.data_ptr<int>(), total_num);

//     total_num = K * c * d;
//     thread_num = 32;
//     block_num = total_num/thread_num;
//     if(block_num == 0){
//         block_num = 1;
//         thread_num = total_num;
//     }
//     libstl::vector<scalar_t> W;
//     new (&W) libstl::vector<scalar_t>(K * c * d);
//     gpu_read_data_from_torchtensor<<<block_num, thread_num>>>(W.gv, w.data_ptr<int>(), total_num);
//     // create_V<<<block_num, thread_num>>>(W.gv);

//     total_num = (N + K - 1) * d;
//     thread_num = 32;
//     block_num = total_num/thread_num;
//     if(block_num == 0){
//         block_num = 1;
//         thread_num = total_num;
//     }
//     if(total_num % thread_num != 0){
//         block_num += 1;
//     }
//     libstl::vector<scalar_t> Y;
//     new (&Y) libstl::vector<scalar_t>((N + K - 1) * d);
//     gpu_read_data_from_torchtensor<<<block_num, thread_num>>>(Y.gv, y.data_ptr<int>(), total_num);

//     // create_V<<<block_num, thread_num>>>(Y.gv);
//     // cal_Y<<<block_num, thread_num>>>(X.gv, W.gv, Y.gv, c, d, N, K);
//     // test1<<<1,1>>>(Y.gv);
//     // test5<<<1,1>>>(Y.gv);

//     double target_distance = 0.07;
//     size_t n0 = (size_t) (1.0 / target_distance) - 1;   
//     double alpha = 0.238, r_mat = 1.72;   
//     size_t cn = 10, dn = 20; 

//     // 生成数据B
//     scalar_t *beta;
//     cudaMalloc((void**)&beta, 1 * sizeof(scalar_t));
//     init_FieldT<<<1,1>>>(beta, 2);

//     total_num = N*2;
//     thread_num = 128;
//     block_num = total_num/thread_num;
//     if(block_num == 0){
//         block_num = 1;
//         thread_num = total_num;
//     }
//     libstl::vector<scalar_t> B;
//     new (&B) libstl::vector<scalar_t>(N*2);
//     create_B_prefix<<<block_num, thread_num>>>(B.gv, N*2, beta);
//     // create_B<<<block_num, thread_num>>>(B.gv, u, beta);
//     // test1<<<1,1>>>(B.gv);

//     conv_prover<scalar_t> p(c,d,N,K,u);
//     conv_verifier<scalar_t> v(c,d,N,K,u);

//     p.read_data(X,W,B);

//     // zk MultiConv协议内容
//     scalar_t *rd = v.gen_rd();
//     p.get_rd(rd);
//     update_Y(Y, rd, d, logd, N, K);

//     scalar_t *S_XW = p.cal_S_XW();
//     // test0<<<1,1>>>(S_XW);
//     v.get_S_XW(S_XW);

//     // (1)
//     sumcheck_prover<scalar_t> p0(logc, c);
//     sumcheck_verifier<scalar_t> v0(logc, c);
//     // sumcheck_prover<scalar_t> p0(logN+1, 2*N);
//     // sumcheck_verifier<scalar_t> v0(logN+1, 2*N);

//     size_t flag = 0;
//     size_t logk = logc / 2;
//     if(logc % 2 == 1){
//         logk += 1;
//         flag = 1;
//     }
//     size_t k = 1 << logk;
//     linear_encode<scalar_t> linear_encode0(k, n0, alpha, r_mat, cn, dn, 2*k);
//     merkle_tree<scalar_t> mt0(logk+1, k*2);
//     commit_prover<scalar_t> comm_p0(logk*2);
//     commit_verifier<scalar_t> comm_v0(logk*2);

//     v0.read_H(S_XW);
//     v0.read_VB(p.X_c[1-p.flag_x], p.W_c[1-p.flag_w], c);
//     p0.read_VB(p.X_c[1-p.flag_x], p.W_c[1-p.flag_w], c);
//     v0.set_idx();
//     for(int i=0;i<logc;i++){
//         scalar_t *rv = v0.gen_random_value();

//         p.updata_X(rv);
//         p.updata_W(rv);

//         scalar_t *res = p0.cal_poly(rv, logc-i);
//         v0.check(res);
//     }
//     // check todo
//     size_t type = 0;   // type=0 sumcheck commit   type=1 logup commit
//     if(flag == 0){
//         comm_p0.read_data(p.X_c[1-p.flag_x], v0.gpu_random_value, type);
//     }else{
//         libstl::vector<scalar_t> data;
//         new (&data) libstl::vector<scalar_t>(2*c);
//         total_num = c;
//         thread_num = 32;
//         block_num = total_num / thread_num;
//         if(block_num == 0){
//             block_num = 1;
//             thread_num = total_num;
//         }
//         gpu_cal_data<<<block_num, thread_num>>>(data.gv, p.X_c[1-p.flag_x].gv, total_num);
//         scalar_t *rr;
//         cudaMalloc((void**)&rr, logk * 2 * sizeof(scalar_t));
//         gpu_cal_random<<<1,logk * 2>>>(rr, v0.gpu_random_value);
//         comm_p0.read_data(data, rr, type);

//         data.free();
//         cudaFree(rr);
//         rr = nullptr;

//     }
//     comm_p0.commit(linear_encode0, mt0);
//     libstl::vector<scalar_t> gamma0 = comm_v0.gen_gamma0();
//     comm_p0.read_gamma0_and_cal(gamma0);
//     comm_v0.eval(linear_encode0, mt0, comm_p0.C1, comm_p0.C1_trans, comm_p0.C2_trans, comm_p0.c_gamma0, comm_p0.c_1, comm_p0.y_gamma0, comm_p0.y_1, comm_p0.r0, comm_p0.r1, comm_p0.Root_idx);

//     libstl::vector<scalar_t> res1;
//     new (&res1) libstl::vector<scalar_t>(1);
//     gpu_read_data<<<1,1>>>(comm_v0.y.gv, res1.gv, 1);

//     if(flag == 0){
//         comm_p0.read_data(p.W_c[1-p.flag_w], v0.gpu_random_value, type);
//     }else{
//         libstl::vector<scalar_t> data;
//         new (&data) libstl::vector<scalar_t>(2*c);
//         total_num = c;
//         thread_num = 32;
//         block_num = total_num / thread_num;
//         if(block_num == 0){
//             block_num = 1;
//             thread_num = total_num;
//         }
//         gpu_cal_data<<<block_num, thread_num>>>(data.gv, p.W_c[1-p.flag_w].gv, total_num);
//         scalar_t *rr;
//         cudaMalloc((void**)&rr, logk * 2 * sizeof(scalar_t));
//         gpu_cal_random<<<1,logk * 2>>>(rr, v0.gpu_random_value);
//         comm_p0.read_data(data, rr, type);
//     }
//     // comm_p0.read_data(p.W_c[1-p.flag_w], v0.gpu_random_value, type);
//     comm_p0.commit(linear_encode0, mt0);
//     gamma0 = comm_v0.gen_gamma0();
//     comm_p0.read_gamma0_and_cal(gamma0);
//     comm_v0.eval(linear_encode0, mt0, comm_p0.C1, comm_p0.C1_trans, comm_p0.C2_trans, comm_p0.c_gamma0, comm_p0.c_1, comm_p0.y_gamma0, comm_p0.y_1, comm_p0.r0, comm_p0.r1, comm_p0.Root_idx);

//     v0.final_check_1(res1, comm_v0.y);
//     // test1<<<1,1>>>(comm_v0.y.gv);
//     res1.free();
    
//     libstl::vector<scalar_t> tmp_B;
//     new (&tmp_B) libstl::vector<scalar_t>(1);
//     gpu_read_data<<<1,1>>>(tmp_B.gv, p0.B.gv);

//     // (2)

//     sumcheck_prover<scalar_t> p1(logN, N);
//     sumcheck_verifier<scalar_t> v1(logN, N);

//     flag = 0;
//     logk = logN / 2;
//     if(logN % 2 == 1){
//         logk += 1;
//         flag = 1;
//     }
//     k = 1 << logk;
//     linear_encode<scalar_t> linear_encode1(k, n0, alpha, r_mat, cn, dn, 2*k);
//     merkle_tree<scalar_t> mt1(logk+1, k*2);
//     commit_prover<scalar_t> comm_p1(logk*2);
//     commit_verifier<scalar_t> comm_v1(logk*2);

//     v1.read_H(p0.V);
//     v1.read_VB(p.X, B, N);
//     p1.read_VB(p.X, B, N);
//     v1.set_idx();
//     for(int i=0;i<logN;i++){
//         scalar_t *rv = v1.gen_random_value();
//         scalar_t *res = p1.cal_poly(rv, logN-i);
//         v1.check(res);
//     }
//     // check todo
//     if(flag == 0){
//         comm_p1.read_data(p.X, v1.gpu_random_value, type);
//     }else{
//         libstl::vector<scalar_t> data;
//         new (&data) libstl::vector<scalar_t>(2*N);
//         total_num = N;
//         thread_num = 32;
//         block_num = total_num / thread_num;
//         if(block_num == 0){
//             block_num = 1;
//             thread_num = total_num;
//         }
//         gpu_cal_data<<<block_num, thread_num>>>(data.gv, p.X.gv, total_num);
//         scalar_t *rr;
//         cudaMalloc((void**)&rr, logk * 2 * sizeof(scalar_t));
//         gpu_cal_random<<<1,logk * 2>>>(rr, v1.gpu_random_value);
//         comm_p1.read_data(data, rr, type);

//         data.free();
//         cudaFree(rr);
//         rr = nullptr;
//     }
//     comm_p1.commit(linear_encode1, mt1);
//     gamma0 = comm_v1.gen_gamma0();
//     comm_p1.read_gamma0_and_cal(gamma0);
//     comm_v1.eval(linear_encode1, mt1, comm_p1.C1, comm_p1.C1_trans, comm_p1.C2_trans, comm_p1.c_gamma0, comm_p1.c_1, comm_p1.y_gamma0, comm_p1.y_1, comm_p1.r0, comm_p1.r1, comm_p1.Root_idx);
//     v1.final_check(comm_v1.y);
//     // (3)

//     sumcheck_prover<scalar_t> p2(logK, K);
//     sumcheck_verifier<scalar_t> v2(logK, K);

//     flag = 0;
//     logk = logK / 2;
//     if(logK % 2 == 1){
//         logk += 1;
//         flag = 1;
//     }
//     // printf("%d\n", (int)logK);
//     k = 1 << logk;
//     linear_encode<scalar_t> linear_encode2(k, n0, alpha, r_mat, cn, dn, 2*k);
//     merkle_tree<scalar_t> mt2(logk+1, k*2);
//     commit_prover<scalar_t> comm_p2(logk*2);
//     commit_verifier<scalar_t> comm_v2(logk*2);
//     // v0.read_H(p0.B);
//     v2.read_H(tmp_B);
//     v2.read_VB(p.W, B, K);
//     p2.read_VB(p.W, B, K);
//     v2.set_idx();
//     for(int i=0;i<logK;i++){
//         scalar_t *rv = v2.gen_random_value();
//         // test0<<<1,1>>>(rv);
//         scalar_t *res = p2.cal_poly(rv, logK-i);
//         v2.check(res);
//     }
//     // printf("%d\n",(int)K);
//     // printf("%d\n",(int)logK);
//     // check todo
//     // comm_p2.read_data(p.W, v2.gpu_random_value, type);
//     if(flag == 0){
//         comm_p2.read_data(p.W, v2.gpu_random_value, type);
//     }else{
//         libstl::vector<scalar_t> data;
//         new (&data) libstl::vector<scalar_t>(2*K);
//         total_num = K;
//         thread_num = 32;
//         block_num = total_num / thread_num;
//         if(block_num == 0){
//             block_num = 1;
//             thread_num = total_num;
//         }
//         gpu_cal_data<<<block_num, thread_num>>>(data.gv, p.W.gv, total_num);
//         scalar_t *rr;
//         cudaMalloc((void**)&rr, logk * 2 * sizeof(scalar_t));
//         gpu_cal_random<<<1,logk * 2>>>(rr, v2.gpu_random_value);
//         comm_p2.read_data(data, rr, type);

//         data.free();
//         cudaFree(rr);
//         rr = nullptr;

//     }
//     // test0_0<<<1,1>>>(v0.gpu_random_value);
//     comm_p2.commit(linear_encode2, mt2);
//     gamma0 = comm_v2.gen_gamma0();
//     comm_p2.read_gamma0_and_cal(gamma0);
//     comm_v2.eval(linear_encode2, mt2, comm_p2.C1, comm_p2.C1_trans, comm_p2.C2_trans, comm_p2.c_gamma0, comm_p2.c_1, comm_p2.y_gamma0, comm_p2.y_1, comm_p2.r0, comm_p2.r1, comm_p2.Root_idx);
//     v2.final_check(comm_v2.y);

//     // (4)
//     sumcheck_prover<scalar_t> p3(logN+1, 2*N);
//     sumcheck_verifier<scalar_t> v3(logN+1, 2*N);

//     flag = 0;
//     logk = (logN+1) / 2;
//     if((logN+1) % 2 == 1){
//         logk += 1;
//         flag = 1;
//     }
//     k = 1 << logk;
//     linear_encode<scalar_t> linear_encode3(k, n0, alpha, r_mat, cn, dn, 2*k);
//     merkle_tree<scalar_t> mt3(logk+1, k*2);
//     commit_prover<scalar_t> comm_p3(logk*2);
//     commit_verifier<scalar_t> comm_v3(logk*2);

//     // libstl::vector<scalar_t> Y1;
//     // new (&Y1) libstl::vector<scalar_t>(2 * N);
//     // total_num = 2*N;
//     // thread_num = 32;
//     // block_num = total_num / thread_num;
//     // if(block_num == 0){
//     //     block_num = 1;
//     //     thread_num = total_num;
//     // }
//     // create_V<<<block_num, thread_num>>>(Y1.gv);

//     v3.read_H(S_XW);
//     v3.read_VB(Y, B, 2*N);
//     p3.read_VB(Y, B, 2*N);
//     v3.set_idx();
//     for(int i=0;i<logN+1;i++){
//         scalar_t *rv = v3.gen_random_value();
//         scalar_t *res = p3.cal_poly(rv, logN+1-i);
//         v3.check(res);
//     }
//     if(flag == 0){
//         comm_p3.read_data(Y, v3.gpu_random_value, type);
//     }else{
//         libstl::vector<scalar_t> data;
//         new (&data) libstl::vector<scalar_t>(N*4);
//         total_num = N*2;
//         thread_num = 32;
//         block_num = total_num / thread_num;
//         if(block_num == 0){
//             block_num = 1;
//             thread_num = total_num;
//         }
//         gpu_cal_data<<<block_num, thread_num>>>(data.gv, Y.gv, total_num);
//         // create_V<<<block_num, thread_num>>>(data.gv);
//         scalar_t *rr;
//         cudaMalloc((void**)&rr, logk * 2 * sizeof(scalar_t));
//         gpu_cal_random<<<1,logk * 2>>>(rr, v3.gpu_random_value);
//         // test0_0<<<1,1>>>(rr, logk * 2);
//         comm_p3.read_data(data, rr, type);

//         data.free();
//         cudaFree(rr);
//         rr = nullptr;

//     }
//     comm_p3.commit(linear_encode3, mt3);
//     gamma0 = comm_v3.gen_gamma0();
//     comm_p3.read_gamma0_and_cal(gamma0);
//     comm_v3.eval(linear_encode3, mt3, comm_p3.C1, comm_p3.C1_trans, comm_p3.C2_trans, comm_p3.c_gamma0, comm_p3.c_1, comm_p3.y_gamma0, comm_p3.y_1, comm_p3.r0, comm_p3.r1, comm_p3.Root_idx);
//     v3.final_check(comm_v3.y);
//     // check todo

//     // cudaDeviceReset();
//     // cudaDeviceSynchronize();

//     p.free();
//     v.free();

//     p0.free();
//     v0.free();
//     linear_encode0.free();
//     mt0.free();
//     comm_p0.free();
//     comm_v0.free();

//     p1.free();
//     v1.free();
//     linear_encode1.free();
//     mt1.free();
//     comm_p1.free();
//     comm_v1.free();

//     p2.free();
//     v2.free();
//     linear_encode2.free();
//     mt2.free();
//     comm_p2.free();
//     comm_v2.free();

//     p3.free();
//     v3.free();
//     linear_encode3.free();
//     mt3.free();
//     comm_p3.free();
//     comm_v3.free();

//     cudaFree(beta);
//     beta = nullptr;
//     B.free();
//     tmp_B.free();

//     X.free();
//     W.free();
//     Y.free();


//     return 1;
// }









