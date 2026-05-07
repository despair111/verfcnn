#include "sumcheck_verifier.cuh"

/* 构造函数 */
template<typename FieldT> 
__global__ void init_0_1_2(FieldT *gpu_0, FieldT *gpu_1, FieldT *gpu_1_2){
//     gpu_0[0] = FieldT(0);
//     gpu_1[0] = FieldT(1);
//     FieldT gpu_2 = FieldT(2);
//     gpu_1_2[0] = gpu_2.inverse();
}

template<typename FieldT> 
__global__ void gpu_change_FieldT_pointer(FieldT **dst, FieldT *source, size_t i){
    dst[i] = source;
}


template<typename FieldT> 
sumcheck_verifier<FieldT>::sumcheck_verifier(size_t n, size_t max_exp){
    this->n = n;
    this->max_exp = max_exp;

    H = (FieldT **)malloc(n * sizeof(FieldT *));
    size_t i = 0;
    for(i=0;i<n;i++){
        cudaMalloc((void**)&H[i], 1 * sizeof(FieldT));
        init_FieldT<<<1, 1>>>(H[i]);
    }

    cudaMalloc((void**)&gpu_1, 1 * sizeof(FieldT));
    cudaMalloc((void**)&gpu_0, 1 * sizeof(FieldT));
    cudaMalloc((void**)&gpu_1_2, 1 * sizeof(FieldT));

    init_0_1_2<<<1,1>>>(gpu_0, gpu_1, gpu_1_2);

    cudaMalloc((void**)&random_value_temp, n * sizeof(FieldT));

    cudaMalloc((void**)&one_rand, 1 * sizeof(FieldT));

    sumcheck_poly = (poly<FieldT> *)malloc(n * sizeof(poly<FieldT>));

    random_value = (FieldT **)malloc(n * sizeof(FieldT *));
    cudaMalloc((void**)&gpu_random_value, n * sizeof(FieldT *));
    for(i=0;i<n;i++){
        cudaMalloc((void**)&random_value[i], n * sizeof(FieldT));
        init_FieldT<<<1, n>>>(random_value[i]);
        gpu_change_FieldT_pointer<<<1,1>>>(gpu_random_value, random_value[i], i);
    }

}


/* 读取H */
template<typename FieldT> 
__global__ void gpu_read_FieldT(FieldT *dst, FieldT *source){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    dst[tid] = source[tid];
}


template<typename FieldT> 
void sumcheck_verifier<FieldT>::read_data(FieldT *H){
    /* 移动数据 */
    FieldT *temp = this->H[n-1];
    size_t i = 0;
    for(i=1;i<n;i++){
        this->H[n-i] = this->H[n-i-1];
    }
    this->H[0] = temp;

    /* 读取数据 */
    gpu_read_FieldT<<<1,1>>>(this->H[0], H);

}


/* 获取多项式 */
template<typename FieldT> 
void sumcheck_verifier<FieldT>::get_poly(FieldT **res){
    //sumcheck_poly = new_poly;
    size_t i = 0;
    for(i=0;i<n;i++){
        sumcheck_poly[i] = poly<FieldT>(max_exp+1, res, i, gpu_1_2);
    }
}

/* check每一轮的数据 */
template<typename FieldT> 
__global__ void gpu_check(FieldT* f0, FieldT* f1, FieldT *current_sum, size_t i){
    if((f0[0] + f1[0]) != current_sum[0]){
        printf("level %d sumcheck failed!\n", i);
    }
}

template<typename FieldT> 
__global__ void gpu_copy_one_rand(FieldT *dst, FieldT *data, size_t i){
    dst[0] = data[i];
}

template<typename FieldT> 
void sumcheck_verifier<FieldT>::check(){
    size_t i = 0;
    for(i=0;i<n;i++){
        FieldT* f0 = sumcheck_poly[i].cal(gpu_0);
        FieldT* f1 = sumcheck_poly[i].cal(gpu_1);
        gpu_check<<<1, 1>>>(f0, f1, H[i], i);
    }
    for(i=0;i<n;i++){
        gpu_copy_one_rand<<<1, 1>>>(one_rand, random_value_temp, i);
        H[i] = sumcheck_poly[i].cal(one_rand);
    }
}

/* 生成随机数 */
template<typename FieldT> 
__global__ void gpu_gen_rv(FieldT *random_value_temp){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    //random_value_temp[tid] = FieldT(tid);
    random_value_temp[tid] = FieldT::one();
}

template<typename FieldT> 
__global__ void gpu_cal_random_value(FieldT **random_value, FieldT *random_value_temp){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    random_value[tid][tid] = random_value_temp[tid];
}


template<typename FieldT> 
FieldT *sumcheck_verifier<FieldT>::generate_random_value(){
    gpu_gen_rv<<<1, n>>>(random_value_temp);
    FieldT *temp = random_value[n-1];
    for(size_t i=n-1;i>=1;i--){
        random_value[i] = random_value[i-1];
    }
    random_value[0] = temp;
    for(size_t i=0;i<n;i++){
        gpu_change_FieldT_pointer<<<1,1>>>(gpu_random_value, random_value[i], i);
    }
    gpu_cal_random_value<<<1,n>>>(gpu_random_value, random_value_temp);
    // test2<<<1,1>>>(random_value[n-1]);
    return random_value_temp;
}
