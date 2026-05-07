#include "gkr_verifier.cuh"


/* ----------------------- */
/*       gkr_verifier      */
/* ----------------------- */
template<typename FieldT>
gkr_verifier<FieldT>::gkr_verifier(size_t data_num, size_t* data_n, cudaStream_t *stream_cal, cudaStream_t *stream_host_to_dev, cudaStream_t *stream_dev_to_host){
    this->data_num = data_num;
    this->data_n = (size_t *)malloc(data_num * sizeof(size_t ));
    for(size_t i=0;i<data_num;i++){
        this->data_n[i] = data_n[i];
    }

    verifier_module = (gkr_verifier_module<FieldT> *)malloc((data_num-1) * sizeof(gkr_verifier_module<FieldT>));
    for(size_t i=0;i<data_num-1;i++){
        size_t type = 0;
        if(i==data_num-2){    // 第一轮sumcheck   // 输出
            type = 2;
        }else if(i==0){    // 最后一轮sumcheck   // 输入
            type = 1;
        }else{
            type = 0;
        }
        verifier_module[i] = gkr_verifier_module<FieldT>(data_n[i+1], data_n[i], type, stream_cal, stream_host_to_dev, stream_dev_to_host);
    }
    cudaMalloc((void**)&root, 1 * sizeof(FieldT));
}

/* 读取数据 */
template<typename FieldT> 
void gkr_verifier<FieldT>::read_data(libstl::vector<FieldT> new_data_input, libstl::vector<FieldT> new_data_output){
    verifier_module[0].read_data(new_data_input, 2);    // 输入
    verifier_module[data_num-2].read_data(new_data_output, 1);   // 输出
}

template<typename FieldT>
__global__ void gpu_read_root(FieldT *root, FieldT *data){
    root[0] = data[0];
}

template<typename FieldT> 
void gkr_verifier<FieldT>::read_root(FieldT *data){
    gpu_read_root<<<1,1>>>(root, data);
}

/* ------------------------------ */
/*       gkr_verifier_module      */
/* ------------------------------ */
template<typename FieldT>
gkr_verifier_module<FieldT>::gkr_verifier_module(size_t data_before_n, size_t data_cur_n, size_t type, cudaStream_t *stream_cal, cudaStream_t *stream_host_to_dev, cudaStream_t *stream_dev_to_host){
    this->data_cur_n = data_cur_n;
    this->data_before_n = data_before_n;
    this->type = type;

    size_t total_num = 0;
    size_t thread_num = 0;
    size_t block_num = 0;

    if(type==1){   // 最后一轮sumcheck   // 输入
        total_num = 1 << data_cur_n;
        thread_num = 32;
        block_num = total_num / thread_num;
        new (&data_input) libstl::vector<FieldT>(total_num);
        init_vector<<<block_num, thread_num>>>(data_input.gv);


    }else if(type==2){    // 第一轮sumcheck   // 输出
        total_num = 1 << data_before_n;
        thread_num = 32;
        block_num = total_num / thread_num;
        new (&data_output) libstl::vector<FieldT>(total_num);
        init_vector<<<block_num, thread_num>>>(data_output.gv);

        g0 = (FieldT **)malloc(data_before_n * sizeof(FieldT *));
        for(size_t i=0;i<data_before_n;i++){
            cudaMalloc((void**)&g0[i], data_before_n * sizeof(FieldT));
            init_FieldT<<<1, data_before_n>>>(g0[i]);
        }

        g0_once = (FieldT **)malloc((2 * data_cur_n-1) * sizeof(FieldT *));
        for(size_t i=0;i<2 * data_cur_n-1;i++){
            cudaMalloc((void**)&g0_once[i], data_before_n * sizeof(FieldT));
            init_FieldT<<<1, data_before_n>>>(g0_once[i]);
        }
    }

    total_num = 1 << data_before_n;
    thread_num = 32;
    block_num = total_num / thread_num;
    new (&V0_g0_temp) libstl::vector<FieldT>(total_num);
    init_vector<<<block_num, thread_num>>>(V0_g0_temp.gv);

    total_num = 1 << data_cur_n;
    thread_num = 32;
    block_num = total_num / thread_num;
    new (&add_temp) libstl::vector<FieldT>(total_num);
    init_vector<<<block_num, thread_num>>>(add_temp.gv);

    sum_bytes_V0_g0 = 0;
    sum_storage_V0_g0 = libstl::alg_sum(left_value_first, V0_g0_temp, sum_bytes_V0_g0);

    sum_bytes_add = 0;
    sum_storage_add = libstl::alg_sum(mul_g_V_u_value, add_temp, sum_bytes_add);

    cudaMalloc((void**)&left_value_first, 1 * sizeof(FieldT));
    cudaMalloc((void**)&left_value_second, 1 * sizeof(FieldT));

    size_t max_exp = 2;
    sumcheck_v = (sumcheck_verifier<FieldT> *)malloc(2 * sizeof(sumcheck_verifier<FieldT>));
    for(size_t i=0;i<2;i++){
        sumcheck_v[i] = sumcheck_verifier<FieldT>(data_cur_n, max_exp);
    }

    V_u = (FieldT **)malloc(data_cur_n * sizeof(FieldT *));
    for(size_t i=0;i<data_cur_n;i++){
        cudaMalloc((void**)&V_u[i], 1 * sizeof(FieldT));
        init_FieldT<<<1, 1>>>(V_u[i]);
    }
    cudaMalloc((void**)&V_v, 1 * sizeof(FieldT));
    cudaMalloc((void**)&final_res, 1 * sizeof(FieldT));

    cudaMalloc((void**)&gpu_second_G, data_before_n * sizeof(libstl::vector<FieldT>));
    cudaMalloc((void**)&gpu_G1_before, data_before_n * sizeof(libstl::vector<FieldT>));
    cudaMalloc((void**)&gpu_G2_before, data_before_n * sizeof(libstl::vector<FieldT>));
    G1_before = new libstl::vector<FieldT>[data_before_n];
    G2_before = new libstl::vector<FieldT>[data_before_n];
    second_G = new libstl::vector<FieldT>[data_before_n];
    for(size_t i=0;i<data_before_n;i++){
        total_num = 1 << (i+1);
        new (&G1_before[i]) libstl::vector<FieldT>(total_num);
        new (&G2_before[i]) libstl::vector<FieldT>(total_num);
        new (&second_G[i]) libstl::vector<FieldT>(total_num);
        if(total_num < 32){
            init_vector<<<1,total_num>>>(G1_before[i].gv);
            init_vector<<<1,total_num>>>(G2_before[i].gv);
            init_vector<<<1,total_num>>>(second_G[i].gv);
        }else{
            thread_num = 32;
            block_num = total_num / thread_num;
            init_vector<<<block_num,thread_num>>>(G1_before[i].gv);
            init_vector<<<block_num,thread_num>>>(G2_before[i].gv);
            init_vector<<<block_num,thread_num>>>(second_G[i].gv);
        }
    }

    cudaMalloc((void**)&gpu_U, data_cur_n * sizeof(libstl::vector<FieldT>));
    U = new libstl::vector<FieldT>[data_cur_n];
    for(size_t i=0;i<data_cur_n;i++){
        total_num = 1 << (i+1);
        new (&U[i]) libstl::vector<FieldT>(total_num);
        if(total_num < 32){
            init_vector<<<1,total_num>>>(U[i].gv);
        }else{
            thread_num = 32;
            block_num = total_num / thread_num;
            init_vector<<<block_num,thread_num>>>(U[i].gv);
        }
    }

    g_u_once = (FieldT **)malloc(data_cur_n * sizeof(FieldT *));
    for(size_t i=0;i<data_cur_n;i++){
        cudaMalloc((void**)&g_u_once[i], data_cur_n * sizeof(FieldT));
        init_FieldT<<<1, 1>>>(g_u_once[i]);
    }

    cudaMalloc((void**)&v, data_cur_n * sizeof(FieldT));

    cudaMalloc((void**)&mul_g_V_u_value, 1 * sizeof(FieldT));
    cudaMalloc((void**)&add_g_V_u_value, 1 * sizeof(FieldT));
    cudaMalloc((void**)&add_g_u_value, 1 * sizeof(FieldT));

    total_num = 1 << data_cur_n;
    thread_num = 32;
    block_num = total_num / thread_num;
    new (&mul_g_V_u) libstl::vector<FieldT>(total_num);
    init_vector<<<block_num, thread_num>>>(mul_g_V_u.gv);
    new (&add_g_V_u) libstl::vector<FieldT>(total_num);
    init_vector<<<block_num, thread_num>>>(add_g_V_u.gv);
    new (&add_g_u) libstl::vector<FieldT>(total_num);
    init_vector<<<block_num, thread_num>>>(add_g_u.gv);

    alpha_beta = (FieldT **)malloc(data_cur_n * sizeof(FieldT *));
    for(size_t i=0;i<data_cur_n;i++){
        cudaMalloc((void**)&alpha_beta[i], 2 * sizeof(FieldT));
        init_FieldT<<<1,2>>>(alpha_beta[i]);
    }

    g_u_before = (FieldT **)malloc((2 * data_cur_n-1) * sizeof(FieldT *));
    g_v_before = (FieldT **)malloc((2 * data_cur_n-1) * sizeof(FieldT *));
    for(size_t i=0;i<(2 * data_cur_n-1);i++){
        cudaMalloc((void**)&g_u_before[i], data_before_n * sizeof(FieldT));
        init_FieldT<<<1, data_before_n>>>(g_u_before[i]);
        cudaMalloc((void**)&g_v_before[i], data_before_n * sizeof(FieldT));
        init_FieldT<<<1, data_before_n>>>(g_v_before[i]);
    }

    u = (FieldT **)malloc(data_cur_n * sizeof(FieldT *));
    for(size_t i=0;i<data_cur_n;i++){
        cudaMalloc((void**)&u[i], data_cur_n * sizeof(FieldT));
        init_FieldT<<<1, data_cur_n>>>(u[i]);
    }

    this->stream_cal = *stream_cal;
    this->stream_dev_to_host = *stream_host_to_dev;
    this->stream_dev_to_host = *stream_dev_to_host;


}


/* 读取数据 */
template<typename FieldT>
__global__ void gpu_verifier_read_data(libstl::vector<FieldT> *dst, libstl::vector<FieldT> *source){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    (*dst)[tid] = (*source)[tid];
}

template<typename FieldT> 
void gkr_verifier_module<FieldT>::read_data(libstl::vector<FieldT> new_data, size_t type){
    if(type==2){   //输入
        size_t data_before_num = 1 << data_before_n;
        size_t thread_num = 32;
        size_t block_num = data_before_num / thread_num;
        gpu_verifier_read_data<<<block_num, thread_num>>>(data_input.gv, new_data.gv);
    }else if(type==1){  //输出
        size_t data_cur_num = 1 << data_cur_n;
        size_t thread_num = 32;
        size_t block_num = data_cur_num / thread_num;
        gpu_verifier_read_data<<<block_num, thread_num>>>(data_output.gv, new_data.gv);
    }
}


/* 生成g0 */
template<typename FieldT>
__global__ void gpu_gen_g0_once(FieldT *data){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    data[tid] = FieldT(tid);
}


template<typename FieldT>
__global__ void gpu_cal_g0(FieldT *dst, FieldT *source, size_t idx){
    dst[idx] = source[idx];
}


template<typename FieldT> 
FieldT *gkr_verifier_module<FieldT>::gen_g0(){
    FieldT *temp = g0[data_before_n-1];
    for(size_t i=data_before_n-1;i>0;i--){
        g0[i] = g0[i-1];
    }
    g0[0] = temp;
    init_FieldT<<<1, data_before_n, 0, stream_cal>>>(g0[0]);

    temp = g0_once[2*data_cur_n-2];
    for(size_t i=2*data_cur_n-2;i>0;i--){
        g0_once[i] = g0_once[i-1];
    }
    g0_once[0] = temp;
    init_FieldT<<<1, data_before_n, 0, stream_cal>>>(g0_once[0]);

    gpu_gen_g0_once<<<1, data_before_n, 0, stream_cal>>>(g0_once[0]);
    for(size_t i=0;i<data_before_n;i++){
        gpu_cal_g0<<<1,1, 0, stream_cal>>>(g0[i], g0_once[0], i);
    }

    return g0_once[0];
}


/* 计算V0(g0) */
template<typename FieldT>
__global__ void gpu_cal_V0_g0_temp(libstl::vector<FieldT> *dst, libstl::vector<FieldT> *source, FieldT *g0, size_t data_before_n){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t data_before_num = 1 << data_before_n;
    size_t num = data_before_num / 2;
    size_t id = tid;
    FieldT gpu_1 = FieldT(1);
    (*dst)[tid] = (*source)[tid];
    for(size_t i=0;i<data_before_n;i++){
        size_t b = id / num;
        if(b==0){
            (*dst)[tid] *= (gpu_1 - g0[i]);
        }else{
            (*dst)[tid] *= g0[i];
        }
        id %= num;
        num /= 2;
    }
}

// template<typename FieldT>
// __global__ void gpu_cal_sum(libstl::vector<FieldT> *data, size_t n){
//     size_t total_num = 1 << n;
//     FieldT temp = FieldT(0);
//     for(size_t i=0;i<total_num;i++){
//         temp += (*data)[i];
//     }
//     printf("%lu\n", temp.as_ulong());
// }


template<typename FieldT> 
void gkr_verifier_module<FieldT>::cal_V0_g0(){
    // 利用data_out和g0[data_before_n-1]来计算V0(g0),写入left_value_first中
    size_t total_num = 1 << data_before_n;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    gpu_cal_V0_g0_temp<<<block_num, thread_num, 0, stream_cal>>>(V0_g0_temp.gv, data_output.gv, g0[data_before_n-1], data_before_n);
    libstl::alg_sum(left_value_first, V0_g0_temp, sum_storage_V0_g0, sum_bytes_V0_g0, stream_cal);
    // gpu_cal_sum<<<1,1>>>(V0_g0_temp.gv, data_before_n);
    // test2<<<1,1>>>(left_value_first);
}


/* 第一个sumcheck的phase_one */
template<typename FieldT> 
void gkr_verifier_module<FieldT>::phase_one_first(){
    // pass 这里并不需要计算什么
}

/* 第一个sumcheck的phase_two */
template<typename FieldT>
__global__ void gpu_read_g_u(FieldT *dst, FieldT *source){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    dst[tid] = source[tid];
}

template<typename FieldT>
__global__ void gpu_get_left_value_second(FieldT *left_value, FieldT *value){
    left_value[0] = value[0];
}

template<typename FieldT> 
void gkr_verifier_module<FieldT>::phase_two_first(){
    // 读取随机数
    FieldT *temp = g_u_once[data_cur_n-1];
    for(size_t i=data_cur_n-1;i>0;i--){
        g_u_once[i] = g_u_once[i-1];
    }
    g_u_once[0] = temp;
    gpu_read_g_u<<<1, data_cur_n, 0, stream_cal>>>(g_u_once[0], sumcheck_v[0].random_value_temp);

    updata_G_U(
        data_before_n,
        second_G, 
        gpu_second_G,
        g0_once[2*data_cur_n-2],
        stream_cal
    );
    updata_G_U(
        data_cur_n,
        U, 
        gpu_U, 
        g_u_once[data_cur_n-1],
        stream_cal
    );

    // 计算接下来sumcheck的左边的值
    gpu_get_left_value_second<<<1, 1, 0, stream_cal>>>(left_value_second, sumcheck_v[0].H[data_cur_n-1]);
}


/* 读取V(u) */
template<typename FieldT>
__global__ void gpu_read_V_u(FieldT *V_u, FieldT *V_u_new){
    V_u[0] =  V_u_new[0];
}

template<typename FieldT> 
void gkr_verifier_module<FieldT>::read_V_u(FieldT *new_V_u){
    size_t i = 0;
    FieldT *temp = V_u[data_cur_n-1];
    for(i=1;i<data_cur_n;i++){
        V_u[data_cur_n-i] = V_u[data_cur_n-1-i];
    }
    V_u[0] = temp;
    gpu_read_V_u<<<1,1,0,stream_cal>>>(V_u[0], new_V_u);
    // test2<<<1,1>>>(V_u[data_cur_n-1]);

}


/* 读取V(v) */
template<typename FieldT>
__global__ void gpu_read_V_v(FieldT *V_v, FieldT *V_v_new){
    V_v[0] =  V_v_new[0];
}

template<typename FieldT> 
void gkr_verifier_module<FieldT>::read_V_v(FieldT *new_V_v){
    gpu_read_V_v<<<1,1,0,stream_cal>>>(V_v, new_V_v);
    // test2<<<1,1>>>(V_v);

}


/* 读取sumcheck的最终结果 */
template<typename FieldT>
__global__ void gpu_get_final_res(FieldT *res, FieldT *value){
    res[0] = value[0];
}

template<typename FieldT> 
void gkr_verifier_module<FieldT>::read_final_res(){
    gpu_get_final_res<<<1, 1,0,stream_cal>>>(final_res, sumcheck_v[1].H[data_cur_n-1]);
}


/* 获取展开u和v */
template<typename FieldT>
__global__ void gpu_get_u_v(FieldT *uv, FieldT *value){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uv[tid] = value[tid];
}

template<typename FieldT> 
void gkr_verifier_module<FieldT>::get_u(){
    FieldT *temp = u[data_cur_n-1];
    for(size_t i=data_cur_n-1;i>0;i--){
        u[i] = u[i-1];
    }
    u[0] = temp;
    gpu_get_u_v<<<1,data_cur_n,0,stream_cal>>>(u[0], sumcheck_v[1].random_value[data_cur_n-1]);
    // test2<<<1,1>>>(u[data_cur_n-1]);
}

template<typename FieldT> 
void gkr_verifier_module<FieldT>::get_v(){
    gpu_get_u_v<<<1,data_cur_n,0,stream_cal>>>(v, sumcheck_v[1].random_value[data_cur_n-1]);
    // test2<<<1,1>>>(v);
}


/* 最后进行check */
template<typename FieldT>
__global__ void gpu_final_check(FieldT *final_res, FieldT *V_v, FieldT *mul_g_V_u_value, FieldT *add_g_V_u_value, FieldT *add_g_u_value, size_t i){
    FieldT temp = mul_g_V_u_value[0] * V_v[0] + add_g_V_u_value[0] + add_g_u_value[0] * V_v[0];
    if(temp == final_res[0]){
        printf("%d", i);
        printf(" level pipeline gkr success!\n");
    }else{
        printf("%d", i);
        printf(" level pipeline gkr failed!\n");
        //printf("%d\n", final_res[0].as_ulong());
    }
}


template<typename FieldT>
__global__ void gpu_cal_add_temp(libstl::vector<FieldT> *dst, libstl::vector<FieldT> *source, FieldT *g0, size_t data_before_n){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t data_before_num = 1 << data_before_n;
    size_t num = data_before_num / 2;
    size_t id = tid;
    FieldT gpu_1 = FieldT(1);
    (*dst)[tid] = (*source)[tid];
    for(size_t i=0;i<data_before_n;i++){
        size_t b = id / num;
        if(b==0){
            (*dst)[tid] *= gpu_1 - g0[i];
        }else{
            (*dst)[tid] *= g0[i];
        }
        id %= num;
        num /= 2;
    }
}

template<typename FieldT> 
void gkr_verifier_module<FieldT>::final_check(size_t i){
    size_t total_num = 1 << data_cur_n;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    size_t matrix_len = 1 << (data_cur_n/2);

    cal_mul_g_V_u<<<block_num, thread_num,0,stream_cal>>>(mul_g_V_u.gv, second_G[data_before_n-1].gv, U[data_cur_n-1].gv, V_u[data_cur_n-1], matrix_len);
    cal_add_g_V_u<<<block_num, thread_num,0,stream_cal>>>(add_g_V_u.gv, second_G[data_before_n-1].gv, U[data_cur_n-1].gv, V_u[data_cur_n-1], matrix_len);
    cal_add_g_u<<<block_num, thread_num,0,stream_cal>>>(add_g_u.gv, second_G[data_before_n-1].gv, U[data_cur_n-1].gv, matrix_len);

    gpu_cal_add_temp<<<block_num, thread_num,0,stream_cal>>>(add_temp.gv, mul_g_V_u.gv, v, data_cur_n);
    libstl::alg_sum(mul_g_V_u_value, add_temp, sum_storage_add, sum_bytes_add, stream_cal);

    gpu_cal_add_temp<<<block_num, thread_num,0,stream_cal>>>(add_temp.gv, add_g_V_u.gv, v, data_cur_n);
    libstl::alg_sum(mul_g_V_u_value, add_temp, sum_storage_add, sum_bytes_add, stream_cal);

    gpu_cal_add_temp<<<block_num, thread_num,0,stream_cal>>>(add_temp.gv, add_g_u.gv, v, data_cur_n);
    libstl::alg_sum(mul_g_V_u_value, add_temp, sum_storage_add, sum_bytes_add, stream_cal);

    // if(i==1){
    //     test2<<<1,1>>>(V_v);
    // }

    // general_expand_cal(mul_g_V_u, temp, v, mul_g_V_u_value, data_cur_n, module_instance);
    // general_expand_cal(add_g_V_u, temp, v, add_g_V_u_value, data_cur_n, module_instance);
    // general_expand_cal(add_g_u, temp, v, add_g_u_value, data_cur_n, module_instance);

    gpu_final_check<<<1,1,0,stream_cal>>>(final_res, V_v, mul_g_V_u_value, add_g_V_u_value, add_g_u_value, i);

}



/* 生成alpha_beta */
template<typename FieldT>
__global__ void gpu_gen_alpha_beta(FieldT *alpha_beta){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    alpha_beta[tid] = FieldT(tid);
}


template<typename FieldT> 
FieldT *gkr_verifier_module<FieldT>::gen_alpha_beta(){
    FieldT *temp = alpha_beta[data_cur_n-1];
    for(size_t i=data_cur_n-1;i>0;i--){
        alpha_beta[i] = alpha_beta[i-1];
    }
    alpha_beta[0] = temp;
    gpu_gen_alpha_beta<<<1,2, 0, stream_cal>>>(alpha_beta[0]);
    return alpha_beta[0];
}

/* 计算除了第一个sumcheck的左边的值 */
template<typename FieldT>
__global__ void gpu_cal_left_value_first(FieldT *left_value_first, FieldT *alpha_beta, FieldT *V_u_before, FieldT *V_v_before){
    left_value_first[0] = alpha_beta[0] * V_u_before[0] + alpha_beta[1] * V_v_before[0];
}

template<typename FieldT> 
void gkr_verifier_module<FieldT>::cal_left_value_first(FieldT *V_u_before, FieldT *V_v_before){
    gpu_cal_left_value_first<<<1,1,0,stream_cal>>>(left_value_first, alpha_beta[0], V_u_before, V_v_before);
}


/* 读取之前u 和 v的值 */
template<typename FieldT> 
void gkr_verifier_module<FieldT>::read_g_u_v_before(FieldT *new_g_u_before, FieldT *new_g_v_before){
    FieldT *temp1 = g_u_before[2*data_cur_n-2];
    FieldT *temp2 = g_v_before[2*data_cur_n-2];
    size_t i = 0;
    for(i=2*data_cur_n-2;i>0;i--){
        g_u_before[i] = g_u_before[i-1];
        g_v_before[i] = g_v_before[i-1];
    }
    g_u_before[0] = temp1;
    g_v_before[0] = temp2;
    gpu_read_g_u_v_before<<<1, data_before_n,0,stream_cal>>>(g_u_before[0], g_v_before[0], new_g_u_before, new_g_v_before);
}


/* phase one */
template<typename FieldT> 
void gkr_verifier_module<FieldT>::phase_one(){
    //pass
}




/* phase two */
template<typename FieldT> 
void gkr_verifier_module<FieldT>::phase_two(){
    // 读取随机数
    FieldT *temp = g_u_once[data_cur_n-1];
    for(size_t i=data_cur_n-1;i>0;i--){
        g_u_once[i] = g_u_once[i-1];
    }
    g_u_once[0] = temp;
    gpu_read_g_u<<<1, data_cur_n,0,stream_cal>>>(g_u_once[0], sumcheck_v[0].random_value_temp);

    // 计算需要的G 和 U
    updata_G_U(     
        data_before_n, 
        G1_before, 
        gpu_G1_before, 
        g_u_before[2*data_cur_n-2],
        stream_cal
    );
    updata_G_U(     
        data_before_n, 
        G2_before, 
        gpu_G2_before, 
        g_v_before[2*data_cur_n-2],
        stream_cal
    );
    updata_G_U(
        data_cur_n,
        U, 
        gpu_U, 
        g_u_once[data_cur_n-1],
        stream_cal
    );

    size_t total_num = 1 << data_before_n;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    gpu_cal_G1_G2_before<<<block_num, thread_num,0,stream_cal>>>(second_G[data_cur_n-1].gv, G1_before[data_before_n-1].gv, G2_before[data_before_n-1].gv, alpha_beta[data_cur_n-1]);

    // 计算接下来sumcheck的左边的值
    gpu_get_left_value_second<<<1, 1,0,stream_cal>>>(left_value_second, sumcheck_v[0].H[data_cur_n-1]);

}

