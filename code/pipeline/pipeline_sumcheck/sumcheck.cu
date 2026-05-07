#define CURVE_ID BLS12_381

#include <stdio.h>
#include <cmath>
#include "../../../BatchZK/depends/libstl-cuda/vector.cuh"
#include "../../../BatchZK/depends/libstl-cuda/algorithm.cuh"
#include <cooperative_groups.h>
#include "../../../BatchZK/modules/sumcheck/primitives/field.cuh"
#include "../../../BatchZK/modules/sumcheck/primitives/projective.cuh"
#include "../../../BatchZK/modules/sumcheck/curves/curve_config.cuh"
#include "../../../BatchZK/modules/sumcheck/test_vecs_381.cuh"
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
    printf("%lu\n", data[3]);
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
__global__ void cal_mul(libstl::vector<FieldT>* dst, libstl::vector<FieldT>* src1, libstl::vector<FieldT>* src2, libstl::vector<FieldT>* src3){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    (*dst)[idx] = (*src1)[idx] * (*src2)[idx] * (*src3)[idx];
    // if(idx < num){
    //     (*dst)[idx] = FieldT::zero();
    // }else{
    //     (*dst)[idx] = (*src1)[idx] * (*src2)[idx];
    // }
}

template<typename FieldT> 
void cal_H(FieldT *H, libstl::vector<FieldT> V, libstl::vector<FieldT> B, size_t logn){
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
void cal_H(FieldT *H, libstl::vector<FieldT> A, libstl::vector<FieldT> B, libstl::vector<FieldT> C, size_t logn){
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
    cal_mul<<<block_num, thread_num>>>(mul_tmp.gv, A.gv, B.gv, C.gv);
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

#include "pipeline_sumcheck_verifier/pipeline_sumcheck_verifier.cuh"
#include "pipeline_sumcheck_prover/pipeline_sumcheck_prover.cuh"

struct cpu_mem{
    unsigned char data[32];
};


int main(){
    int device_id = 1;
    cudaDeviceProp prop;
    cudaError_t error = cudaGetDeviceProperties(&prop, device_id);
    error = cudaSetDevice(device_id);

    size_t logn = 22;
    size_t n = 1 << logn;

    size_t total_num = n;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    } 

    // 生成数据V
    libstl::vector<scalar_t> A;
    new (&A) libstl::vector<scalar_t>(n);
    create_V<<<block_num, thread_num>>>(A.gv);

    libstl::vector<scalar_t> B;
    new (&B) libstl::vector<scalar_t>(n);
    create_V<<<block_num, thread_num>>>(B.gv);

    libstl::vector<scalar_t> C;
    new (&C) libstl::vector<scalar_t>(n);
    create_V<<<block_num, thread_num>>>(C.gv);

    // total_num = n;
    // thread_num = 128;
    // block_num = total_num / thread_num;
    // if(block_num == 0){
    //     block_num = 1;
    //     thread_num = total_num;
    // } 

    scalar_t *H1;
    cudaMalloc((void**)&H1, 1 * sizeof(scalar_t));
    scalar_t *H2;
    cudaMalloc((void**)&H2, 1 * sizeof(scalar_t));
    scalar_t *H3;
    cudaMalloc((void**)&H3, 1 * sizeof(scalar_t));
    init_FieldT<<<1,1>>>(H1, 0);
    init_FieldT<<<1,1>>>(H2, 0);
    init_FieldT<<<1,1>>>(H3, 0);
    cal_H(H1, A, logn);
    cal_H(H2, A, B, logn);
    cal_H(H3, A, B, C, logn);

    pipeline_sumcheck_prover<scalar_t> p(logn);
    pipeline_sumcheck_verifier<scalar_t> v(logn);
    
    v.read_H(H1);
    v.read_H(H2);
    v.read_H(H3);

    p.read_data(A, total_num);
    p.read_data(A, B, total_num);
    p.read_data(A, B, C, total_num);

    scalar_t *rv = v.gen_pipeline_rv();

    libstl::vector<scalar_t> data;
    new (&data) libstl::vector<scalar_t>(n);
    // create_V<<<block_num, thread_num>>>(data.gv);
    cudaStream_t stream_host_to_dev;
    cudaStreamCreate(&stream_host_to_dev);
    cpu_mem *cpu_data;
    cudaHostAlloc( (void**)&cpu_data, n * sizeof(cpu_mem), cudaHostAllocDefault);

    libstl::vector<scalar_t> data1;
    new (&data1) libstl::vector<scalar_t>(n);
    cudaStream_t stream_dev_to_host;
    cudaStreamCreate(&stream_dev_to_host);
    cpu_mem *cpu_data1;
    cudaHostAlloc( (void**)&cpu_data, n * sizeof(cpu_mem), cudaHostAllocDefault);

    // cudaMemcpyAsync(data._data, cpu_data, n * sizeof(cpu_mem),cudaMemcpyHostToDevice,stream_host_to_dev);

    cudaEvent_t     start, stop;
    float   elapsedTime;
    cudaEventCreate( &start );
    cudaEventCreate( &stop );
    cudaEventRecord(start, 0);
    int count = 10;
    for(int c=0;c<count;c++){
        // cudaMemcpy(data._data, cpu_data, n * sizeof(cpu_mem),cudaMemcpyHostToDevice);
        // cudaMemcpyAsync(data._data, cpu_data, n * sizeof(cpu_mem),cudaMemcpyHostToDevice,stream_host_to_dev);
        // cudaMemcpyAsync(cpu_data1, data1._data, n/2 * sizeof(cpu_mem),cudaMemcpyHostToDevice,stream_dev_to_host);
        scalar_t *res = p.cal_pipeline_poly(rv, 2);
        // cudaDeviceSynchronize();
    }
    cudaEventRecord(stop, 0);
    cudaEventSynchronize( stop );
    cudaEventElapsedTime( &elapsedTime,start, stop ) ;
    printf( "Time to generate:  %3.3f ms\n", elapsedTime/count );

    // test0_0<<<1,1>>>(res);
    
    // test0_0<<<1,1>>>(rv);

    // cudaEvent_t     start, stop;
    // float   elapsedTime;
    // cudaEventCreate( &start );
    // cudaEventCreate( &stop );
    // cudaEventRecord(start, 0);
    // int count = 1;
    // for(int c=0;c<count;c++){


        // 定义prover和verifier
        

        // v.read_H(H);
        // total_num = n;
        // v.read_VB(V, B, total_num);
        // p.read_VB(V, B, total_num);
        // // 进行sumcheck
        // v.set_idx();
        // for(int i=0;i<logn;i++){
        //     scalar_t *rv = v.gen_random_value();
        //     scalar_t *res = p.cal_poly(rv, logn-i);
        //     v.check(res);

        // }

    // }

    // cudaEventRecord(stop, 0);
    // cudaEventSynchronize( stop );
    // cudaEventElapsedTime( &elapsedTime,start, stop ) ;
    // printf( "Time to generate:  %3.3f ms\n", elapsedTime/count );


    cudaDeviceReset();
}


