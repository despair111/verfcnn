#include "poly.cuh"

/* 数据复制 */
template<typename FieldT> 
__global__ void poly_copy_data(FieldT *dst, FieldT **source, size_t i){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    dst[tid] = source[tid][i];
}

template<typename FieldT> 
__global__ void cal_coe(FieldT *poly_coe, FieldT *poly_value, size_t num, FieldT *gpu_1_2){
    if(num==2){
        poly_coe[0] = poly_value[0];
        poly_coe[1] = poly_value[1];
        poly_coe[1] -= poly_value[0];
    }else if(num==3){
        FieldT gpu_2 = FieldT(2);
        FieldT gpu_3 = FieldT(3);
        poly_coe[0] = poly_value[0];
        poly_coe[1] = gpu_2 * poly_value[1];
        poly_coe[1] -= gpu_1_2[0] * (poly_value[2] + gpu_3 * poly_value[0]);
        poly_coe[2] = (poly_value[0] + poly_value[2]) * gpu_1_2[0];
        poly_coe[2] -= poly_value[1];
    }
}

/* 构造函数 */
template<typename FieldT> 
poly<FieldT>::poly(size_t num){
    this->num = num;
    cudaMalloc((void**)&poly_value, num * sizeof(FieldT));
    cudaMalloc((void**)&poly_coe, num * sizeof(FieldT));
    init_FieldT<<<1, num>>>(poly_value);
    init_FieldT<<<1, num>>>(poly_coe);
}

template<typename FieldT> 
poly<FieldT>::poly(size_t num, FieldT **value, size_t i, FieldT *gpu_1_2_value){
    this->num = num;
    this->gpu_1_2 = gpu_1_2_value;

    cudaMalloc((void**)&poly_value, num * sizeof(FieldT));
    cudaMalloc((void**)&poly_coe, num * sizeof(FieldT));

    poly_copy_data<<<1,num>>>(poly_value, value, i);
    cal_coe<<<1,1>>>(poly_coe, poly_value, num, gpu_1_2);
}


/* 多项式的计算 */
template<typename FieldT> 
__global__ void gpu_cal(FieldT *poly_coe, FieldT *temp, FieldT *value, size_t poly_num){
    size_t i = 0;
    temp[0] = FieldT(0);
    for(i=0;i<poly_num;i++){
        temp[0] *= value[0];
        temp[0] += poly_coe[poly_num-i-1];
    }
}

template<typename FieldT> 
FieldT *poly<FieldT>::cal(FieldT *value){
    FieldT *temp;
    cudaMalloc((void**)&temp, 1 * sizeof(FieldT));
    gpu_cal<<<1,1>>>(poly_coe, temp, value, num);
    return temp;
}
