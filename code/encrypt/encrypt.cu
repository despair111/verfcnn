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


/*以下是加法同态加密具体实现*/
template<typename Projective, typename FieldT>
__global__ void gpu_cal_M_point(libstl::vector<Projective> *M, libstl::vector<FieldT> *x, size_t total_num){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < total_num){
        (*M)[idx] = Projective::generator() * (*x)[idx];
    }
}

template<typename Projective, typename FieldT>
__global__ void gpu_cal_C1_C2(
    libstl::vector<Projective> *M, libstl::vector<Projective> *C1, libstl::vector<Projective> *C2, 
    FieldT *k, FieldT *x, size_t total_num, size_t num
){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < num){
        (*C1)[idx] = k[0] * Projective::generator();
    }else if(idx < total_num){
        size_t inner_idx = idx-num;
        (*C2)[inner_idx] = (*M)[inner_idx] + k[0] * x[0] * Projective::generator();
    }
}



template<typename Projective, typename FieldT>
void encrypt(
    libstl::vector<Projective> M, libstl::vector<Projective> C1, libstl::vector<Projective> C2, 
    FieldT *k, FieldT *x, size_t logn
){
    size_t n = 1 << logn;
    size_t total_num = 2 * n;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    if(total_num % thread_num != 0){
        block_num += 1;
    }
    gpu_cal_C1_C2<<<block_num, thread_num>>>(M.gv, C1.gv, C2.gv, k, x, total_num, n);
}

template<typename Projective, typename FieldT>
__global__ void gpu_cal_z(libstl::vector<Projective> *C1, libstl::vector<Projective> *C2, libstl::vector<Projective> *z, FieldT *x, size_t total_num){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < total_num){
        (*z)[idx] = (*C2)[idx] - x[0] * (*C1)[idx];
    }
}

template<typename Projective, typename FieldT>
void decrypt(libstl::vector<Projective> C1, libstl::vector<Projective> C2, libstl::vector<Projective> z, FieldT *x, size_t logn){
    size_t n = 1 << logn;
    size_t total_num = n;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    if(total_num % thread_num != 0){
        block_num += 1;
    }
    gpu_cal_z<<<block_num, thread_num>>>(C1.gv, C2.gv, z.gv, x, total_num);
}


template<typename Projective, typename FieldT>
__global__ void gpu_verifier_cal(
    libstl::vector<Projective> *C1, libstl::vector<Projective> *tmp_C1, libstl::vector<Projective> *C2, libstl::vector<Projective> *tmp_C2, 
    Projective *H, size_t total_num, FieldT *rv, size_t i, size_t logn
){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < total_num){
        FieldT r = rv[i];
        if(i != logn-1){
            (*tmp_C1)[idx] = (*C1)[idx] *(FieldT::one()-r) +  (*C1)[idx + total_num] * r;
            (*tmp_C2)[idx] = (*C2)[idx] *(FieldT::one()-r) +  (*C2)[idx + total_num] * r;
        }else{
            H[0] = (*C1)[idx] * (FieldT::one()-r) +  (*C1)[idx + total_num] * r;
            H[1] = (*C2)[idx] * (FieldT::one()-r) +  (*C2)[idx + total_num] * r;
        }
    }
}

// template<typename Projective, typename FieldT>
// __global__ void gpu_verifier_cal(
//     libstl::vector<Projective> *C1, libstl::vector<Projective> *tmp_C1, libstl::vector<Projective> *C2, libstl::vector<Projective> *tmp_C2, 
//     Projective *H, size_t total_num, FieldT *rv, size_t i, size_t logn
// ){
//     size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
//     if(idx < total_num){
//         FieldT r = rv[i];
//         if(i != logn-2){
//             Projective tmp0 = (*C1)[idx] *(FieldT::one()-r) +  (*C1)[idx + total_num + total_num] * r;
//             Projective tmp1 = (*C1)[idx + total_num] *(FieldT::one()-r) +  (*C1)[idx + total_num + total_num + total_num] * r;
//             (*tmp_C1)[idx] = tmp0 *(FieldT::one()-r) +  tmp1 * r;
//             tmp0 = (*C2)[idx] *(FieldT::one()-r) +  (*C2)[idx + total_num + total_num] * r;
//             tmp1 = (*C2)[idx + total_num] *(FieldT::one()-r) +  (*C2)[idx + total_num + total_num + total_num] * r;
//             (*tmp_C2)[idx] = tmp0 *(FieldT::one()-r) +  tmp1 * r;
//         }else{
//             Projective tmp0 = (*C1)[idx] *(FieldT::one()-r) +  (*C1)[idx + total_num + total_num] * r;
//             Projective tmp1 = (*C1)[idx + total_num] *(FieldT::one()-r) +  (*C1)[idx + total_num + total_num + total_num] * r;
//             H[0] = tmp0 *(FieldT::one()-r) +  tmp1 * r;
//             tmp0 = (*C2)[idx] *(FieldT::one()-r) +  (*C2)[idx + total_num + total_num] * r;
//             tmp1 = (*C2)[idx + total_num] *(FieldT::one()-r) +  (*C2)[idx + total_num + total_num + total_num] * r;
//             H[1] = tmp0 *(FieldT::one()-r) +  tmp1 * r;
//         }
//     }
// }


template<typename Projective, typename FieldT>
void verifier_cal(libstl::vector<Projective> C1, libstl::vector<Projective> C2, FieldT *rv, Projective *H, size_t logn){
    size_t n = 1 << logn;
    libstl::vector<Projective> tmp_C1;
    new (&tmp_C1) libstl::vector<Projective>(n);

    libstl::vector<Projective> tmp_C2;
    new (&tmp_C2) libstl::vector<Projective>(n);

    size_t total_num = n >> 2;
    size_t thread_num = 0;
    size_t block_num = 0;
    for(size_t i=0;i<logn;i++){
        thread_num = 32;
        block_num = total_num / thread_num;
        if(total_num % thread_num != 0){
            block_num += 1;
        }
        if(i == 0){
            gpu_verifier_cal<<<block_num, thread_num>>>(C1.gv, tmp_C1.gv, C2.gv, tmp_C2.gv, H, total_num, rv, i, logn);
        }else{
            gpu_verifier_cal<<<block_num, thread_num>>>(tmp_C1.gv, tmp_C1.gv, tmp_C2.gv, tmp_C2.gv, H, total_num, rv, i, logn);
        }
        total_num >>= 1;
    }
    // for(size_t i=0;i<logn;i+=2){
    //     thread_num = 32;
    //     block_num = total_num / thread_num;
    //     if(total_num % thread_num != 0){
    //         block_num += 1;
    //     }
    //     if(i == 0){
    //         gpu_verifier_cal<<<block_num, thread_num>>>(C1.gv, tmp_C1.gv, C2.gv, tmp_C2.gv, H, total_num, rv, i, logn);
    //     }else{
    //         gpu_verifier_cal<<<block_num, thread_num>>>(tmp_C1.gv, tmp_C1.gv, tmp_C2.gv, tmp_C2.gv, H, total_num, rv, i, logn);
    //     }
    //     total_num >>= 1;
    // }


}


template<typename Projective, typename FieldT>
__global__ void gpu_cal_encrypt_one(Projective *H1, Projective *H, Projective *res, FieldT *x){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx == 0){
        H1[0] = H[0];
    }else{
        H1[1] = res[0] + H[0] * x[0];
    }
}

template<typename Projective, typename FieldT>
void encrypt_one(Projective *res, Projective *H, Projective *H1, FieldT *rv, FieldT *x, size_t logn){
    gpu_cal_encrypt_one<<<1,2>>>(H1, H, res, x);
}

// EC-ElGamal 方法进行同态加密
int main(){
    int device_id = 1;
    cudaDeviceProp prop;
    cudaError_t error = cudaGetDeviceProperties(&prop, device_id);
    error = cudaSetDevice(device_id);

    size_t logn = 18;  //  718.839 ms
    // size_t logn = 22;  // 6115.886 ms
    size_t n = 1 << logn;

    using G1Projective = Projective<point_field_t, scalar_t, generator_x, generator_y, b>;

    libstl::vector<G1Projective> M;
    new (&M) libstl::vector<G1Projective>(n);

    size_t total_num = n;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    libstl::vector<scalar_t> origin;
    new (&origin) libstl::vector<scalar_t>(n);
    create_V<<<block_num, thread_num>>>(origin.gv);

    // gpu_cal_M_point<<<block_num, thread_num>>>(M.gv, origin.gv, total_num);

    scalar_t *x;  // 私钥
    scalar_t *k;   // 随机数
    cudaMalloc((void**)&x, 1 * sizeof(scalar_t));
    cudaMalloc((void**)&k, 1 * sizeof(scalar_t));
    init_FieldT<<<1,1>>>(x, 2);
    init_FieldT<<<1,1>>>(k, 2);

    scalar_t *rv;   // 随机数
    cudaMalloc((void**)&rv, logn * sizeof(scalar_t));
    init_FieldT<<<1,logn>>>(rv, 2);

    libstl::vector<G1Projective> C1;
    new (&C1) libstl::vector<G1Projective>(n);

    libstl::vector<G1Projective> C2;
    new (&C2) libstl::vector<G1Projective>(n);

    libstl::vector<G1Projective> z;
    new (&z) libstl::vector<G1Projective>(n);

    G1Projective *H;
    cudaMalloc((void**)&H, 2 * sizeof(G1Projective));

    G1Projective *H1;
    cudaMalloc((void**)&H1, 2 * sizeof(G1Projective));

    cudaEvent_t     start, stop;
    float   elapsedTime;
    cudaEventCreate( &start );
    cudaEventCreate( &stop );
    cudaEventRecord(start, 0);

    int count = 2;
    for(int i=0;i<count;i++){
        gpu_cal_M_point<<<block_num, thread_num>>>(M.gv, origin.gv, total_num);
        encrypt(M, C1, C2, k, x, logn);

        encrypt_one(H, H, H1, rv, x, logn);
        verifier_cal(C1, C2, rv, H, logn);

        // decrypt(C1, C2, z, x, logn);

        // test1<<<1,1>>>(origin.gv);
    }
    cudaEventRecord(stop, 0);
    cudaEventSynchronize( stop );
    cudaEventElapsedTime( &elapsedTime,start, stop ) ;
    printf( "Time to generate:  %3.3f ms\n", elapsedTime/count );

    // libstl::vector<scalar_t> z;
    // new (&z) libstl::vector<scalar_t>(n);

    // scalar_t *rv;   // 随机数
    // cudaMalloc((void**)&rv, logn * sizeof(scalar_t));
    // init_FieldT<<<1,logn>>>(rv, 2);

    // scalar_t *G;    // 生成元
    // scalar_t *d;  // 私钥
    // scalar_t *k;   // 随机数
    // cudaMalloc((void**)&G, 1 * sizeof(scalar_t));
    // cudaMalloc((void**)&d, 1 * sizeof(scalar_t));
    // cudaMalloc((void**)&k, 1 * sizeof(scalar_t));
    // init_FieldT<<<1,1>>>(G, 2);
    // init_FieldT<<<1,1>>>(d, 2);
    // init_FieldT<<<1,1>>>(k, 2);

    // scalar_t *H;   
    // cudaMalloc((void**)&H, 2 * sizeof(scalar_t));

    // scalar_t *H1;   
    // cudaMalloc((void**)&H1, 2 * sizeof(scalar_t));

    // cudaEvent_t     start, stop;
    // float   elapsedTime;
    // cudaEventCreate( &start );
    // cudaEventCreate( &stop );
    // cudaEventRecord(start, 0);

    // int count = 1;
    // for(int i=0;i<count;i++){
    //     encrypt(x, C1, C2, G, d, k, logn);
    //     verifier_cal(C1, C2, rv, H, logn);

    //     // test0<<<1,1>>>(H);

    //     encrypt_one(H, H, H1, rv, G, d, k, logn);
    //     // test0<<<1,1>>>(H1);

    //     decrypt(C1, C2, z, d, logn);

    //     // test1<<<1,1>>>(z.gv);
    // }

    // cudaEventRecord(stop, 0);
    // cudaEventSynchronize( stop );
    // cudaEventElapsedTime( &elapsedTime,start, stop ) ;
    // printf( "Time to generate:  %3.3f ms\n", elapsedTime/count );

    cudaDeviceReset();

}






