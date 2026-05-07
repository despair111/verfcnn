#include "gkr_prover.cuh"


/* --------------------- */
/*       gkr_prover      */
/* --------------------- */
template<typename FieldT>
gkr_prover<FieldT>::gkr_prover(size_t data_num, size_t* data_n, cudaStream_t *stream_cal, cudaStream_t *stream_host_to_dev, cudaStream_t *stream_dev_to_host){
    this->data_num = data_num;
    this->data_n = (size_t *)malloc(data_num * sizeof(size_t ));
    for(size_t i=0;i<data_num;i++){
        this->data_n[i] = data_n[i];
    }

    prover_module = (gkr_prover_module<FieldT> *)malloc((data_num-1) * sizeof(gkr_prover_module<FieldT>));
    for(size_t i=0;i<data_num-1;i++){
        size_t type = 0;
        if(i==data_num-2){
            type = 1;
        }else{
            type = 0;
        }
        prover_module[i] = gkr_prover_module<FieldT>(data_n[i+1], data_n[i], type, stream_cal, stream_host_to_dev, stream_dev_to_host);
    }

    this->stream_cal = *stream_cal;
    this->stream_dev_to_host = *stream_host_to_dev;
    this->stream_dev_to_host = *stream_dev_to_host;

}

/* 读取数据 */
template<typename FieldT>
void gkr_prover<FieldT>::read_data(libstl::vector<FieldT> *data1, libstl::vector<FieldT> *data2){
    for(size_t i=0;i<data_num-1;i++){
        prover_module[i].read_data(data1[i], data2[i]);
    }
}



/* ---------------------------- */
/*       gkr_prover_module      */
/* ---------------------------- */
template<typename FieldT>
gkr_prover_module<FieldT>::gkr_prover_module(size_t data_before_n, size_t data_cur_n, size_t type, cudaStream_t *stream_cal, cudaStream_t *stream_host_to_dev, cudaStream_t *stream_dev_to_host){
    this->data_cur_n = data_cur_n;
    this->data_before_n = data_before_n;
    this->type = type;

    size_t total_num = 1 << data_cur_n;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    new (&data1) libstl::vector<FieldT>(total_num);
    new (&data2) libstl::vector<FieldT>(total_num);
    init_vector<<<block_num, thread_num>>>(data1.gv);
    init_vector<<<block_num, thread_num>>>(data2.gv);

    g0_once = (FieldT **)malloc(data_cur_n * sizeof(FieldT *));
    for(size_t i=0;i<data_cur_n;i++){
        cudaMalloc((void**)&g0_once[i], data_before_n * sizeof(FieldT));
        init_FieldT<<<1, data_before_n>>>(g0_once[i]);
    }

    cudaMalloc((void**)&gpu_first_G, data_before_n * sizeof(libstl::vector<FieldT>));
    cudaMalloc((void**)&gpu_second_G, data_before_n * sizeof(libstl::vector<FieldT>));
    cudaMalloc((void**)&gpu_G1_before, data_before_n * sizeof(libstl::vector<FieldT>));
    cudaMalloc((void**)&gpu_G2_before, data_before_n * sizeof(libstl::vector<FieldT>));
    first_G = new libstl::vector<FieldT>[data_before_n];
    second_G = new libstl::vector<FieldT>[data_before_n];
    G1_before = new libstl::vector<FieldT>[data_before_n];
    G2_before = new libstl::vector<FieldT>[data_before_n];
    for(size_t i=0;i<data_before_n;i++){
        total_num = 1 << (i+1);
        new (&first_G[i]) libstl::vector<FieldT>(total_num);
        new (&second_G[i]) libstl::vector<FieldT>(total_num);
        new (&G1_before[i]) libstl::vector<FieldT>(total_num);
        new (&G2_before[i]) libstl::vector<FieldT>(total_num);
        if(total_num < 32){
            init_vector<<<1,total_num>>>(first_G[i].gv);
            init_vector<<<1,total_num>>>(second_G[i].gv);
            init_vector<<<1,total_num>>>(G1_before[i].gv);
            init_vector<<<1,total_num>>>(G2_before[i].gv);
        }else{
            thread_num = 32;
            block_num = total_num / thread_num;
            init_vector<<<block_num,thread_num>>>(first_G[i].gv);
            init_vector<<<block_num,thread_num>>>(second_G[i].gv);
            init_vector<<<block_num,thread_num>>>(G1_before[i].gv);
            init_vector<<<block_num,thread_num>>>(G2_before[i].gv);
        }
    }

    cudaMalloc((void**)&gpu_U, data_cur_n * sizeof(libstl::vector<FieldT>));
    cudaMalloc((void**)&gpu_G1, data_cur_n * sizeof(libstl::vector<FieldT>));
    cudaMalloc((void**)&gpu_G2, data_cur_n * sizeof(libstl::vector<FieldT>));
    U = new libstl::vector<FieldT>[data_cur_n];
    G1 = new libstl::vector<FieldT>[data_cur_n];
    G2 = new libstl::vector<FieldT>[data_cur_n];
    for(size_t i=0;i<data_cur_n;i++){
        total_num = 1 << (i+1);
        new (&U[i]) libstl::vector<FieldT>(total_num);
        new (&G1[i]) libstl::vector<FieldT>(total_num);
        new (&G2[i]) libstl::vector<FieldT>(total_num);
        if(total_num < 32){
            init_vector<<<1,total_num>>>(U[i].gv);
            init_vector<<<1,total_num>>>(G1[i].gv);
            init_vector<<<1,total_num>>>(G2[i].gv);
        }else{
            thread_num = 32;
            block_num = total_num / thread_num;
            init_vector<<<block_num,thread_num>>>(U[i].gv);
            init_vector<<<block_num,thread_num>>>(G1[i].gv);
            init_vector<<<block_num,thread_num>>>(G2[i].gv);
        }
    }


    total_num = 1 << data_cur_n;
    thread_num = 32;
    block_num = total_num / thread_num;
    new (&mul_g_V_y) libstl::vector<FieldT>(total_num);
    init_vector<<<block_num, thread_num>>>(mul_g_V_y.gv);
    new (&add_g_V_y) libstl::vector<FieldT>(total_num);
    init_vector<<<block_num, thread_num>>>(add_g_V_y.gv);
    new (&add_g) libstl::vector<FieldT>(total_num);
    init_vector<<<block_num, thread_num>>>(add_g.gv);

    new (&mul_g_V_u) libstl::vector<FieldT>(total_num);
    init_vector<<<block_num, thread_num>>>(mul_g_V_u.gv);
    new (&add_g_V_u) libstl::vector<FieldT>(total_num);
    init_vector<<<block_num, thread_num>>>(add_g_V_u.gv);
    new (&add_g_u) libstl::vector<FieldT>(total_num);
    init_vector<<<block_num, thread_num>>>(add_g_u.gv);

    total_num = 1 << data_before_n;
    thread_num = 32;
    block_num = total_num / thread_num;
    new (&G1_G2_before_first) libstl::vector<FieldT>(total_num);
    init_vector<<<block_num, thread_num>>>(G1_G2_before_first.gv);
    new (&G1_G2_before_second) libstl::vector<FieldT>(total_num);
    init_vector<<<block_num, thread_num>>>(G1_G2_before_second.gv);

    cudaMalloc((void**)&V_u, 1 * sizeof(FieldT));
    cudaMalloc((void**)&V_v, 1 * sizeof(FieldT));

    g_u_once = (FieldT **)malloc(data_cur_n * sizeof(FieldT *));
    for(size_t i=0;i<data_cur_n;i++){
        cudaMalloc((void**)&g_u_once[i], data_cur_n * sizeof(FieldT));
        init_FieldT<<<1,data_cur_n>>>(g_u_once[i]);
    }
    cudaMalloc((void**)&g_v_once, data_cur_n * sizeof(FieldT));
    init_FieldT<<<1,data_cur_n>>>(g_v_once);

    alpha_beta = (FieldT **)malloc(data_cur_n * sizeof(FieldT *));
    for(size_t i=0;i<data_cur_n;i++){
        cudaMalloc((void**)&alpha_beta[i], 2 * sizeof(FieldT));
        init_FieldT<<<1,2>>>(alpha_beta[i]);
    }

    g_u_before = (FieldT **)malloc(data_cur_n * sizeof(FieldT *));
    g_v_before = (FieldT **)malloc(data_cur_n * sizeof(FieldT *));
    for(size_t i=0;i<data_cur_n;i++){
        cudaMalloc((void**)&g_u_before[i], data_before_n * sizeof(FieldT));
        init_FieldT<<<1, data_before_n>>>(g_u_before[i]);
        cudaMalloc((void**)&g_v_before[i], data_before_n * sizeof(FieldT));
        init_FieldT<<<1, data_before_n>>>(g_v_before[i]);
    }

    size_t item_num = 3;  
    size_t exp[item_num] = {2, 2, 1};
    size_t max_exp = 2;

    sumcheck_p = (sumcheck_prover<FieldT> *)malloc(2 * sizeof(sumcheck_prover<FieldT>));
    for(size_t i=0;i<2;i++){
        sumcheck_p[i] = sumcheck_prover<FieldT>(item_num, exp, data_cur_n, max_exp, *stream_cal, *stream_host_to_dev, *stream_dev_to_host);
    }

    this->stream_cal = *stream_cal;
    this->stream_dev_to_host = *stream_host_to_dev;
    this->stream_dev_to_host = *stream_dev_to_host;

}



/* 读取数据 */
template<typename FieldT>
__global__ void gpu_prover_read_data(libstl::vector<FieldT> *dst, libstl::vector<FieldT> *source){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    (*dst)[tid] = (*source)[tid];
}


template<typename FieldT>
void gkr_prover_module<FieldT>::read_data(libstl::vector<FieldT> data1, libstl::vector<FieldT> data2){
    size_t total_num = 1 << data_cur_n;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    gpu_prover_read_data<<<block_num, thread_num>>>(this->data1.gv, data1.gv);
    gpu_prover_read_data<<<block_num, thread_num>>>(this->data2.gv, data2.gv);
}

/* 读取g0 */
template<typename FieldT>
__global__ void gpu_read_g0(FieldT *dst, FieldT *source){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    dst[tid] = source[tid];
}

template<typename FieldT>
void gkr_prover_module<FieldT>::read_g0(FieldT *g0){
    FieldT *temp = g0_once[data_cur_n-1];
    for(size_t i=data_cur_n-1;i>0;i--){
        g0_once[i] = g0_once[i-1];
    }
    g0_once[0] = temp;
    init_FieldT<<<1, data_before_n, 0, stream_cal>>>(g0_once[0]);
    gpu_read_g0<<<1, data_before_n, 0, stream_cal>>>(g0_once[0], g0);
}


/* 第一个sumcheck的phase_one */
template<typename FieldT>
__global__ void gpu_copy_G_U(libstl::vector<FieldT> *dst, libstl::vector<FieldT> *source){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    (*dst)[2 * tid] = (*source)[tid];
}

template<typename FieldT>
__global__ void gpu_init_G_U(libstl::vector<FieldT> *data){
    (*data)[0] = FieldT(1);
    (*data)[1] = FieldT(0);
}

// template<typename FieldT>
// __global__ void gpu_move_G_U(libstl::vector<FieldT> *gpu_data){
//     size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
//     size_t id = tid;
//     size_t level = 0;
//     size_t start = 1;
//     while(id/2!=0){
//         level++;
//         id/=2;
//         start*=2;
//     }
//     if(tid!=0){
//         size_t place=tid-start;
//         (*gpu_data[level].gv)[2*place] = (*gpu_data[level].gv)[place];
//     }
// }

template<typename FieldT>
__global__ void gpu_updata_G_U(libstl::vector<FieldT> *gpu_data, FieldT *r){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t id = tid;
    size_t level = 0;
    size_t start = 1;
    FieldT gpu_1 = FieldT(1);
    while(id/2!=0){
        level++;
        id/=2;
        start*=2;
    }
    if(tid!=0){
        size_t place=tid-start;
        (*gpu_data[level].gv)[2*place+1] = (*gpu_data[level].gv)[2*place] * r[level];
        (*gpu_data[level].gv)[2*place] = (*gpu_data[level].gv)[2*place] * (gpu_1 - r[level]);
    }
}


template<typename FieldT>
void updata_G_U(size_t n, libstl::vector<FieldT> *data, libstl::vector<FieldT> *gpu_data, FieldT *g0, cudaStream_t stream_cal){
    size_t total_num = 0;
    size_t thread_num = 0;
    size_t block_num = 0;
    for(size_t i=n-1;i>0;i--){
        total_num = 1 << i;
        thread_num = 32;
        block_num = total_num / thread_num;
        if(block_num == 0){
            block_num = 1;
            thread_num = total_num;
        }
        gpu_copy_G_U<<<block_num, thread_num, 0, stream_cal>>>(data[i].gv, data[i-1].gv);
    }
    gpu_init_G_U<<<1,2, 0, stream_cal>>>(data[0].gv);

    for(size_t i=0;i<n;i++){
        gpu_change_vector_pointer<<<1,1, 0, stream_cal>>>(gpu_data, data[i].gv, i);
    }

    total_num = 1 << n;
    thread_num = 32;
    block_num = total_num / thread_num;
    // gpu_move_G_U<<<block_num, thread_num>>>(gpu_data);
    gpu_updata_G_U<<<block_num, thread_num, 0, stream_cal>>>(gpu_data, g0);

}

template<typename FieldT>
__global__ void cal_mul_g_V_y(libstl::vector<FieldT> *mul_g_V_y, libstl::vector<FieldT> *G, libstl::vector<FieldT> *data, size_t matrix_len){
    size_t tid = threadIdx.x + blockIdx.x * blockDim.x;
    size_t line = tid / matrix_len;
    size_t row = tid % matrix_len;
    size_t z_line = line;
    size_t z_row = matrix_len-1-row;
    size_t y_line = matrix_len-1-line;
    size_t y_row = matrix_len-1-row;
    (*mul_g_V_y)[tid] = (*G)[z_line * matrix_len + z_row] * (*data)[y_line * matrix_len + y_row];
}

template<typename FieldT>
__global__ void cal_add_g_V_y(libstl::vector<FieldT> *add_g_V_y, libstl::vector<FieldT> *G, libstl::vector<FieldT> *data, size_t matrix_len){
    size_t tid = threadIdx.x + blockIdx.x * blockDim.x;
    size_t line = tid / matrix_len;
    size_t row = tid % matrix_len;
    size_t z_line = line;
    size_t z_row = row;
    size_t y_line = matrix_len-1-line;
    size_t y_row = matrix_len-1-row;
    (*add_g_V_y)[tid] = (*G)[z_line * matrix_len + z_row] * (*data)[y_line * matrix_len + y_row];
}


template<typename FieldT>
__global__ void cal_add_g(libstl::vector<FieldT> *add_g, libstl::vector<FieldT> *G, size_t matrix_len){
    size_t tid = threadIdx.x + blockIdx.x * blockDim.x;
    size_t line = tid / matrix_len;
    size_t row = tid % matrix_len;
    size_t z_line = line;
    size_t z_row = row;
    (*add_g)[tid] = (*G)[z_line * matrix_len + z_row];
}

template<typename FieldT>
void gkr_prover_module<FieldT>::phase_one_first(){
    // 首先更新这一阶段需要用到的G  0.324 ms
    updata_G_U(
        data_before_n,
        first_G, 
        gpu_first_G, 
        g0_once[0],
        stream_cal
    );

    // 计算需要用到的中间结果  0.309 ms
    size_t total_num = 1 << data_cur_n;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    size_t matrix_len = 1 << (data_cur_n/2);
    cal_mul_g_V_y<<<block_num, thread_num, 0, stream_cal>>>(mul_g_V_y.gv, first_G[data_before_n-1].gv, data1.gv, matrix_len);  // 没有普遍性
    cal_add_g_V_y<<<block_num, thread_num, 0, stream_cal>>>(add_g_V_y.gv, first_G[data_before_n-1].gv, data1.gv, matrix_len);
    cal_add_g<<<block_num, thread_num, 0, stream_cal>>>(add_g.gv, first_G[data_before_n-1].gv, matrix_len);
}


/* 第一个sumcheck的phase_two */
template<typename FieldT>
__global__ void cal_mul_g_V_u(libstl::vector<FieldT> *mul_g_V_u, libstl::vector<FieldT> *G, libstl::vector<FieldT> *U, FieldT *V_u, size_t matrix_len){
    size_t tid = threadIdx.x + blockIdx.x * blockDim.x;
    size_t line = tid / matrix_len;
    size_t row = tid % matrix_len;
    size_t z_line = matrix_len-1-line;
    size_t z_row = row;
    size_t x_line = matrix_len-1-line;
    size_t x_row = matrix_len-1-row;
    (*mul_g_V_u)[tid] = V_u[0] * (*G)[z_line * matrix_len + z_row] * (*U)[x_line * matrix_len + x_row];
}

template<typename FieldT>
__global__ void cal_add_g_V_u(libstl::vector<FieldT> *add_g_V_u, libstl::vector<FieldT> *G, libstl::vector<FieldT> *U, FieldT *V_u, size_t matrix_len){
    size_t tid = threadIdx.x + blockIdx.x * blockDim.x;
    size_t line = tid / matrix_len;
    size_t row = tid % matrix_len;
    size_t z_line = matrix_len-1-line;
    size_t z_row = matrix_len-1-row;
    size_t x_line = matrix_len-1-line;
    size_t x_row = matrix_len-1-row;
    (*add_g_V_u)[tid] = V_u[0] * (*G)[z_line * matrix_len + z_row] * (*U)[x_line * matrix_len + x_row];
}

template<typename FieldT>
__global__ void cal_add_g_u(libstl::vector<FieldT> *add_g_u, libstl::vector<FieldT> *G, libstl::vector<FieldT> *U, size_t matrix_len){
    size_t tid = threadIdx.x + blockIdx.x * blockDim.x;
    size_t line = tid / matrix_len;
    size_t row = tid % matrix_len;
    size_t z_line = matrix_len-1-line;
    size_t z_row = matrix_len-1-row;
    size_t x_line = matrix_len-1-line;
    size_t x_row = matrix_len-1-row;
    (*add_g_u)[tid] = (*G)[z_line * matrix_len + z_row] * (*U)[x_line * matrix_len + x_row];
}


template<typename FieldT>
__global__ void gpu_read_u_v(FieldT *dst, FieldT *source){
    size_t tid = threadIdx.x + blockIdx.x * blockDim.x;
    dst[tid] = source[tid];
}


template<typename FieldT>
void gkr_prover_module<FieldT>::phase_two_first(){
    // 保留g_u_once展开值
    FieldT *temp = g_u_once[data_cur_n-1];
    for(size_t i=data_cur_n-1;i>0;i--){
        g_u_once[i] = g_u_once[i-1];
    }
    g_u_once[0] = temp;
    gpu_read_u_v<<<1, data_cur_n, 0, stream_cal>>>(g_u_once[0], sumcheck_p[0].one_rv);

    // 计算需要的G 和 U
    updata_G_U(
        data_before_n,
        second_G, 
        gpu_second_G, 
        g0_once[data_cur_n-1],
        stream_cal
    );

    updata_G_U(
        data_cur_n,
        U, 
        gpu_U, 
        sumcheck_p[0].one_rv,
        stream_cal
    );

    size_t total_num = 1 << data_cur_n;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    size_t matrix_len = 1 << (data_cur_n/2);

    cal_mul_g_V_u<<<block_num, thread_num, 0, stream_cal>>>(mul_g_V_u.gv, second_G[data_before_n-1].gv, U[data_cur_n-1].gv, V_u, matrix_len);
    cal_add_g_V_u<<<block_num, thread_num, 0, stream_cal>>>(add_g_V_u.gv, second_G[data_before_n-1].gv, U[data_cur_n-1].gv, V_u, matrix_len);
    cal_add_g_u<<<block_num, thread_num, 0, stream_cal>>>(add_g_u.gv, second_G[data_before_n-1].gv, U[data_cur_n-1].gv, matrix_len);

}


/* 读取V(u) */
template<typename FieldT>
__global__ void gpu_read_V_u(FieldT *V_u, libstl::vector<FieldT> *data, size_t n){
    size_t num = 1 << n;
    size_t place = num-2;
    V_u[0] = (*data[1].gv)[place];
}

template<typename FieldT>
FieldT *gkr_prover_module<FieldT>::get_V_u(){
    // 读取V(u)
    gpu_read_V_u<<<1,1,0,stream_cal>>>(V_u, sumcheck_p[0].prover_module[0].gpu_data_next, data_cur_n);
    // test2<<<1,1>>>(V_u);
    return V_u;
}


/* 读取V(v) */
template<typename FieldT>
__global__ void gpu_read_V_v(FieldT *V_v, libstl::vector<FieldT> *data, size_t n){
    size_t num = 1 << n;
    size_t place = num-2;
    V_v[0] = (*data[1].gv)[place];
}

template<typename FieldT>
FieldT *gkr_prover_module<FieldT>::get_V_v(){
    // 读取V(u)
    gpu_read_V_v<<<1,1,0,stream_cal>>>(V_v, sumcheck_p[1].prover_module[0].gpu_data_next, data_cur_n);
    // test2<<<1,1>>>(V_v);
    return V_v;
}




/* 读取g_v_once */
template<typename FieldT>
void gkr_prover_module<FieldT>::read_g_v_once(){
    gpu_read_u_v<<<1, data_cur_n,0,stream_cal>>>(g_v_once, sumcheck_p[1].one_rv);

    updata_G_U(     // 计算第二个sumcheck的G
        data_cur_n, 
        G1, 
        gpu_G1, 
        g_u_once[data_cur_n-1],
        stream_cal
    );
    updata_G_U(     // 计算第二个sumcheck的G
        data_cur_n, 
        G2, 
        gpu_G2, 
        g_v_once,
        stream_cal
    );

    // test1<<<1,1>>>(G1[data_cur_n-1].gv);
    // test1<<<1,1>>>(G2[data_cur_n-1].gv);

}


/* 读取alpha_beta */
template<typename FieldT>
__global__ void gpu_read_alpha_beta(FieldT *dst, FieldT *source){
    size_t tid = threadIdx.x + blockIdx.x * blockDim.x;
    dst[tid] = source[tid];
}

template<typename FieldT>
void gkr_prover_module<FieldT>::read_alpha_beta(FieldT *data){
    FieldT *temp = alpha_beta[data_cur_n-1];
    for(size_t i=data_cur_n-1;i>0;i--){
        alpha_beta[i] = alpha_beta[i-1];
    }
    alpha_beta[0] = temp;
    gpu_read_alpha_beta<<<1,2, 0, stream_cal>>>(alpha_beta[0], data);
}



/* 获取上一轮的G1G2，并计算G1_G2_before_first */
template<typename FieldT>
__global__ void gpu_cal_G1_G2_before(libstl::vector<FieldT> *G_first, libstl::vector<FieldT> *G1, libstl::vector<FieldT> *G2, FieldT *alpha_beta){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    (*G_first)[tid] = alpha_beta[0] * (*G1)[tid]+ alpha_beta[1] * (*G2)[tid];

}

template<typename FieldT>
void gkr_prover_module<FieldT>::cal_G1_G2_before_first(libstl::vector<FieldT> G1, libstl::vector<FieldT> G2){  
    size_t total_num = 1 << data_before_n;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    gpu_cal_G1_G2_before<<<block_num, thread_num,0,stream_cal>>>(G1_G2_before_first.gv, G1.gv, G2.gv, alpha_beta[0]);
}



/* 读取上一轮的u和v */
template<typename FieldT>
__global__ void gpu_read_g_u_v_before(FieldT *g_u_before, FieldT *g_v_before, FieldT *new_g_u_before, FieldT *new_g_v_before){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    g_u_before[tid] = new_g_u_before[tid];
    g_v_before[tid] = new_g_v_before[tid];

}

template<typename FieldT> 
void gkr_prover_module<FieldT>::read_g_u_v_before(FieldT *new_g_u_before, FieldT *new_g_v_before){
    FieldT *temp1 = g_u_before[data_cur_n-1];
    FieldT *temp2 = g_v_before[data_cur_n-1];
    for(size_t i=data_cur_n-1;i>0;i--){
        g_u_before[i] = g_u_before[i-1];
        g_v_before[i] = g_v_before[i-1];
    }
    g_u_before[0] = temp1;
    g_v_before[0] = temp2;
    gpu_read_g_u_v_before<<<1, data_before_n,0,stream_cal>>>(g_u_before[0], g_v_before[0], new_g_u_before, new_g_v_before);
}


/* phase one */
template<typename FieldT> 
void gkr_prover_module<FieldT>::phase_one(){
    // 计算需要用到的中间结果  0.309 ms
    size_t total_num = 1 << data_cur_n;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    size_t matrix_len = 1 << (data_cur_n/2);
    cal_mul_g_V_y<<<block_num, thread_num,0,stream_cal>>>(mul_g_V_y.gv, G1_G2_before_first.gv, data1.gv, matrix_len);  // 没有普遍性
    cal_add_g_V_y<<<block_num, thread_num,0,stream_cal>>>(add_g_V_y.gv, G1_G2_before_first.gv, data1.gv, matrix_len);
    cal_add_g<<<block_num, thread_num,0,stream_cal>>>(add_g.gv, G1_G2_before_first.gv, matrix_len);

}



/* phase two */
template<typename FieldT> 
void gkr_prover_module<FieldT>::phase_two(){
    // 保留g_u_once展开值
    FieldT *temp = g_u_once[data_cur_n-1];
    for(size_t i=data_cur_n-1;i>0;i--){
        g_u_once[i] = g_u_once[i-1];
    }
    g_u_once[0] = temp;
    gpu_read_u_v<<<1, data_cur_n,0,stream_cal>>>(g_u_once[0], sumcheck_p[0].one_rv);

    // 计算需要的G 和 U   0.967 ms
    updata_G_U(     
        data_before_n, 
        G1_before, 
        gpu_G1_before, 
        g_u_before[data_cur_n-1],
        stream_cal
    );

    updata_G_U(     
        data_before_n, 
        G2_before, 
        gpu_G2_before, 
        g_v_before[data_cur_n-1],
        stream_cal
    );

    updata_G_U(
        data_cur_n,
        U, 
        gpu_U, 
        sumcheck_p[0].one_rv,
        stream_cal
    );

    size_t total_num = 1 << data_before_n;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    gpu_cal_G1_G2_before<<<block_num, thread_num,0,stream_cal>>>(G1_G2_before_second.gv, G1_before[data_before_n-1].gv, G2_before[data_before_n-1].gv, alpha_beta[data_cur_n-1]);   // 0.120 ms

    total_num = 1 << data_cur_n;
    thread_num = 32;
    block_num = total_num / thread_num;
    size_t matrix_len = 1 << (data_cur_n/2);

    // 0.362 ms
    cal_mul_g_V_u<<<block_num, thread_num,0,stream_cal>>>(mul_g_V_u.gv, G1_G2_before_second.gv, U[data_cur_n-1].gv, V_u, matrix_len);
    cal_add_g_V_u<<<block_num, thread_num,0,stream_cal>>>(add_g_V_u.gv, G1_G2_before_second.gv, U[data_cur_n-1].gv, V_u, matrix_len);
    cal_add_g_u<<<block_num, thread_num,0,stream_cal>>>(add_g_u.gv, G1_G2_before_second.gv, U[data_cur_n-1].gv, matrix_len);
}


