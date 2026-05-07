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



/* 加法同态加密 */
template<typename FieldT> 
__global__ void gpu_cal_C1_C2(
    libstl::vector<FieldT> *C1, libstl::vector<FieldT> *C2, libstl::vector<FieldT> *x, 
    FieldT *G, FieldT *d, FieldT *k, size_t total_num, size_t num
){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < num){
        (*C1)[idx] = k[0] * G[0];
    }else if(idx < total_num){
        size_t inner_idx = idx-num;
        (*C2)[inner_idx] = (*x)[inner_idx] + k[0] * G[0] * d[0];
    }
}

template<typename FieldT> 
void encrypt(libstl::vector<FieldT> x, libstl::vector<FieldT> C1, libstl::vector<FieldT> C2, FieldT *G, FieldT *d, FieldT *k, size_t logn){
    size_t n = 1 << logn;
    size_t total_num = 2 * n;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    if(total_num % thread_num != 0){
        block_num += 1;
    }
    gpu_cal_C1_C2<<<block_num, thread_num>>>(C1.gv, C2.gv, x.gv, G, d, k, total_num, n);

}

template<typename FieldT> 
__global__ void gpu_cal_encrypt_one(FieldT *H1, FieldT *H,  FieldT *res, FieldT *d){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx == 0){
        H1[0] = H[0];
    }else{
        H1[1] = res[0] + H[0] * d[0];
    }
}



template<typename FieldT> 
void encrypt_one(FieldT *res, FieldT *H, FieldT *H1, FieldT *rv, FieldT *G, FieldT *d, FieldT *k, size_t logn){
    gpu_cal_encrypt_one<<<1,2>>>(H1, H, res, d);
}


template<typename FieldT> 
__global__ void gpu_cal_z(libstl::vector<FieldT> *C1, libstl::vector<FieldT> *C2, libstl::vector<FieldT> *z, FieldT *d, size_t total_num){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < total_num){
        (*z)[idx] = (*C2)[idx] - d[0] * (*C1)[idx];
    }
}

template<typename FieldT> 
void decrypt(libstl::vector<FieldT> C1, libstl::vector<FieldT> C2, libstl::vector<FieldT> z, FieldT *d, size_t logn){
    size_t n = 1 << logn;
    size_t total_num = n;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    if(total_num % thread_num != 0){
        block_num += 1;
    }
    gpu_cal_z<<<block_num, thread_num>>>(C1.gv, C2.gv, z.gv, d, total_num);
}


/* verifier计算 */ 
template<typename FieldT>
__global__ void gpu_verifier_cal(
    libstl::vector<FieldT> *C1, libstl::vector<FieldT> *tmp_C1, libstl::vector<FieldT> *C2, libstl::vector<FieldT> *tmp_C2, 
    FieldT *H, size_t total_num, FieldT *rv, size_t i, size_t logn
){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < total_num){
        FieldT r = rv[i];
        if(i != logn-1){
            (*tmp_C1)[idx] = (*C1)[idx] *(FieldT::one()-r) +  (*C1)[idx + total_num] * r;
            (*tmp_C2)[idx] = (*C2)[idx] *(FieldT::one()-r) +  (*C2)[idx + total_num] * r;
        }else{
            // printf("%lu\n", (*C1)[idx]);
            // printf("%lu\n", (*C1)[idx + total_num]);
            // printf("%lu\n", (*C2)[idx]);
            // printf("%lu\n", (*C2)[idx + total_num]);
            // printf("%lu\n", r);
            H[0] = (*C1)[idx] * (FieldT::one()-r) +  (*C1)[idx + total_num] * r;
            H[1] = (*C2)[idx] * (FieldT::one()-r) +  (*C2)[idx + total_num] * r;
        }
    }
}


template<typename FieldT>
void verifier_cal(libstl::vector<FieldT> C1, libstl::vector<FieldT> C2, FieldT *rv, FieldT *H, size_t logn){
    size_t n = 1 << logn;
    libstl::vector<scalar_t> tmp_C1;
    new (&tmp_C1) libstl::vector<scalar_t>(n);

    libstl::vector<scalar_t> tmp_C2;
    new (&tmp_C2) libstl::vector<scalar_t>(n);

    size_t total_num = n >> 1;
    size_t thread_num = 0;
    size_t block_num = 0;
    for(size_t i=0;i<logn;i++){
        thread_num = 32;
        block_num = total_num / thread_num;
        if(total_num % thread_num != 0){
            block_num += 1;
        }
        // printf("%d\n", (int)total_num);
        // printf("%d\n", (int)block_num);
        // printf("%d\n", (int)thread_num);
        if(i == 0){
            gpu_verifier_cal<<<block_num, thread_num>>>(C1.gv, tmp_C1.gv, C2.gv, tmp_C2.gv, H, total_num, rv, i, logn);
        }else{
            gpu_verifier_cal<<<block_num, thread_num>>>(tmp_C1.gv, tmp_C1.gv, tmp_C2.gv, tmp_C2.gv, H, total_num, rv, i, logn);
        }
        total_num >>= 1;
    }


}



// EC-ElGamal 方法进行同态加密
int main(){
    size_t logn = 23;
    size_t n = 1 << logn;

    size_t total_num = n;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    libstl::vector<scalar_t> x;
    new (&x) libstl::vector<scalar_t>(n);
    create_V<<<block_num, thread_num>>>(x.gv);

    libstl::vector<scalar_t> C1;
    new (&C1) libstl::vector<scalar_t>(n);

    libstl::vector<scalar_t> C2;
    new (&C2) libstl::vector<scalar_t>(n);

    libstl::vector<scalar_t> z;
    new (&z) libstl::vector<scalar_t>(n);

    scalar_t *rv;   // 随机数
    cudaMalloc((void**)&rv, logn * sizeof(scalar_t));
    init_FieldT<<<1,logn>>>(rv, 2);

    scalar_t *G;    // 生成元
    scalar_t *d;  // 私钥
    scalar_t *k;   // 随机数
    cudaMalloc((void**)&G, 1 * sizeof(scalar_t));
    cudaMalloc((void**)&d, 1 * sizeof(scalar_t));
    cudaMalloc((void**)&k, 1 * sizeof(scalar_t));
    init_FieldT<<<1,1>>>(G, 2);
    init_FieldT<<<1,1>>>(d, 2);
    init_FieldT<<<1,1>>>(k, 2);

    scalar_t *H;   
    cudaMalloc((void**)&H, 2 * sizeof(scalar_t));

    scalar_t *H1;   
    cudaMalloc((void**)&H1, 2 * sizeof(scalar_t));

    cudaEvent_t     start, stop;
    float   elapsedTime;
    cudaEventCreate( &start );
    cudaEventCreate( &stop );
    cudaEventRecord(start, 0);

    int count = 1;
    for(int i=0;i<count;i++){
        encrypt(x, C1, C2, G, d, k, logn);
        verifier_cal(C1, C2, rv, H, logn);

        // test0<<<1,1>>>(H);

        encrypt_one(H, H, H1, rv, G, d, k, logn);
        // test0<<<1,1>>>(H1);

        decrypt(C1, C2, z, d, logn);

        // test1<<<1,1>>>(z.gv);
    }

    cudaEventRecord(stop, 0);
    cudaEventSynchronize( stop );
    cudaEventElapsedTime( &elapsedTime,start, stop ) ;
    printf( "Time to generate:  %3.3f ms\n", elapsedTime/count );

    cudaDeviceReset();

}






