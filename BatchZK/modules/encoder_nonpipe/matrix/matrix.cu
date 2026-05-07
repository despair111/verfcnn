#include "matrix.cuh"

template<typename FieldT>
__global__ void test1(libstl::vector<FieldT> *data){
    printf("%d\n",(*data)[0].as_ulong());
    printf("%d\n",(*data)[1].as_ulong());
}


__global__ void test2(size_t *data){
    printf("%d\n",data[0]);
    printf("%d\n",data[1]);
}

/* 构造函数 */
template<typename FieldT>
__global__ void init_vector(libstl::vector<FieldT>* data){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    (*data)[tid] = FieldT(0);
}


__global__ void init_size(size_t *data){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    data[tid] = 0;
}

template<typename FieldT> 
matrix<FieldT>::matrix(double new_alpha, double new_r, size_t new_n0, size_t new_C_degree, size_t new_D_degree, size_t new_row){
    /* 读取数据 */
    alpha = new_alpha;
    r = new_r;
    n0 = new_n0;
    C_degree = new_C_degree;
    D_degree = new_D_degree;
    init_row = new_row;

    size_t i = 0;
    size_t row = init_row;
    count = 0;
    while(row > n0){
        count++;
        row = (size_t )(row * alpha);
    }

    C = (graph<FieldT>* )malloc(count * sizeof(graph<FieldT>));
    D = (graph<FieldT>* )malloc(count * sizeof(graph<FieldT>));

    row = init_row;

    for(i=0;i<count;i++){
        size_t L = row;
        size_t R = (size_t )(alpha * L);
        // printf("------------------------------\n");
        C[i] = graph<FieldT>(L, R, C_degree);
        // printf("%d\n", L);
        // printf("%d\n", R);
        L = (size_t)(r * R);
        if(i==count-1){
            L = R;
        }
        R = (size_t)(row * (r - 1) - L);

        D[i] = graph<FieldT>(L, R, D_degree);
        
        row = (size_t)(alpha * row);
        // printf("%d\n", L);
        // printf("%d\n", R);
    }
}


/* encode */
// template<typename FieldT>
// __global__ void gpu_cal_matrix_mul(libstl::vector<FieldT> *data, size_t **gpu_neighbor, libstl::vector<FieldT> *gpu_weight, libstl::vector<FieldT> *res, size_t total_num, size_t len, size_t degree){
//     size_t tid = blockIdx.x * blockDim.x + threadIdx.x;    // column
//     size_t i = 0;
//     size_t j = 0;
//     for(i=0;i<len;i++){
//         for(j=0;j<degree;j++){
//             if(gpu_neighbor[i][j]==tid){
//                 (*res)[tid] += (*data)[i] * (*(gpu_weight[i].gv))[j];
//             }
//         }
//     }
// }

template<typename FieldT>
__global__ void gpu_cal_matrix_mul(libstl::vector<FieldT> *res, libstl::vector<FieldT> *data, libstl::vector<FieldT> *weight, size_t **gpu_r_neighbor, size_t *num){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x; 
    int n = num[tid];
    (*res)[tid] = FieldT(0);
    for(size_t i=0;i<n;i++){
        (*res)[tid] += (*data)[gpu_r_neighbor[tid][i]] * (*weight[tid].gv)[gpu_r_neighbor[tid][i]];
    }
}   




template<typename FieldT>
__global__ void gpu_copy_data(libstl::vector<FieldT> *res, libstl::vector<FieldT> *x, libstl::vector<FieldT> *c1 ,libstl::vector<FieldT> *c2, size_t num1, size_t num2, size_t num3){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if(tid<num1){
        (*res)[tid] = (*x)[tid];
    }else if(tid<num1+num2){
        (*res)[tid] = (*c1)[tid-num1];
    }else if(tid<num1+num2+num3){
        (*res)[tid] = (*c2)[tid-num1-num2];
    }
}

template<typename FieldT> 
void encode(libstl::vector<FieldT> data, libstl::vector<FieldT> res, size_t dep, graph<FieldT> *C, graph<FieldT> *D, size_t n0, size_t len){
    if(n0 >= len){
        res = data;
        return ;
    }
    size_t total_num = 0;
    size_t thread_num = 0;
    size_t block_num = 0;
    size_t i = 0;
    // 1、temp1 = data * C
    thread_num = 32;
    total_num = C[dep].R;
    block_num = total_num / thread_num;
    if(total_num % thread_num!=0){
        block_num += 1;
    }
    libstl::vector<FieldT> temp1 = libstl::vector<FieldT>(block_num * thread_num);
    init_vector<<<block_num, thread_num>>>(temp1.gv);

    // printf("%d\n", C[dep].R);

    gpu_cal_matrix_mul<<<block_num, thread_num>>>(temp1.gv, data.gv, C[dep].gpu_weight, C[dep].gpu_r_neighbor, C[dep].r_num);
    //gpu_cal_matrix_mul<<<block_num, thread_num>>>(data.gv, C[dep].gpu_neighbor, C[dep].gpu_weight, temp1.gv, total_num, C[dep].L, C[dep].degree);

    // 2、temp1递归 --> temp2
    thread_num = 32;
    total_num = D[dep].L;
    block_num = total_num / thread_num;
    if(total_num % thread_num!=0){
        block_num += 1;
    }
    libstl::vector<FieldT> temp2 = libstl::vector<FieldT>(block_num * thread_num);
    init_vector<<<block_num, thread_num>>>(temp2.gv);

    encode(temp1, temp2, dep+1, C, D, n0, C[dep].R);

    // 3、temp3 = temp2 * D
    thread_num = 32;
    total_num = D[dep].R;
    block_num = total_num / thread_num;
    if(total_num % thread_num!=0){
        block_num += 1;
    }
    libstl::vector<FieldT> temp3 = libstl::vector<FieldT>(block_num * thread_num);
    init_vector<<<block_num, thread_num>>>(temp3.gv);

    gpu_cal_matrix_mul<<<block_num, thread_num>>>(temp3.gv, temp2.gv, D[dep].gpu_weight, D[dep].gpu_r_neighbor, D[dep].r_num);
    // gpu_cal_matrix_mul<<<block_num, thread_num>>>(temp2.gv, D[dep].gpu_neighbor, D[dep].gpu_weight, temp3.gv, total_num, D[dep].L, D[dep].degree);

    // 4、连接data temp2 temp3 ---> res
    thread_num = 32;
    total_num = C[dep].L + D[dep].L + D[dep].R;
    block_num = total_num / thread_num;
    if(total_num % thread_num!=0){
        block_num += 1;
    }
    gpu_copy_data<<<block_num, thread_num>>>(res.gv, data.gv, temp2.gv, temp3.gv, C[dep].L, D[dep].L, D[dep].R);
    
}


template<typename FieldT> 
libstl::vector<FieldT> matrix<FieldT>::encode_data(libstl::vector<FieldT> data){
    size_t dep = 0;
    size_t total_num = C[dep].L + D[dep].L + D[dep].R;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    if(total_num % thread_num!=0){
        block_num += 1;
    }
    libstl::vector<FieldT> res = libstl::vector<FieldT>(block_num * thread_num);
    init_vector<<<block_num, thread_num>>>(res.gv);
    //test5<<<1,1>>>(res, total_num);
    encode(data, res, dep, C, D, n0, C[dep].L);
    return res;
}



/* --------------------------------- */
/*                graph              */
/* --------------------------------- */
template<typename FieldT>
__global__ void rand_weight(libstl::vector<FieldT>* data){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    (*data)[tid] = FieldT(tid);
}


__global__ void rand_neighbor(size_t *data, int rr, size_t idx, size_t *r_num){
    data[idx] = rr;
    r_num[rr] += 1;
}

template<typename FieldT>
__global__ void gpu_change_vec_pointer(libstl::vector<FieldT> *gpu_data, libstl::vector<FieldT> *data, size_t i){
    gpu_data[i].gv = data;
}

__global__ void gpu_change_size_pointer(size_t **gpu_data, size_t *data, size_t i){
    gpu_data[i] = data;
}



__global__ void gpu_cal_r_neighbor(size_t **gpu_r_neighbor, size_t *neighbor, size_t *now, size_t i, size_t j){
    gpu_r_neighbor[neighbor[j]][now[neighbor[j]]] = i;
}

template<typename FieldT> 
graph<FieldT>::graph(size_t new_L, size_t new_R, size_t new_degree){
    L = new_L;
    R = new_R;
    degree = new_degree;

    neighbor = (size_t **)malloc(L * sizeof(size_t *));
    weight = new libstl::vector<FieldT>[R];
    cudaMalloc((void**)&gpu_neighbor, L * sizeof(size_t *));
    cudaMalloc((void**)&gpu_r_neighbor, R * sizeof(size_t *));
    cudaMalloc((void**)&gpu_weight, R * sizeof(libstl::vector<FieldT> ));

    r_neighbor = (size_t **)malloc(R * sizeof(size_t *));
    cudaMalloc((void**)&r_num, R * sizeof(size_t *));
    init_size<<<1, R>>>(r_num);

    cpu_r_num = (size_t *)malloc(R * sizeof(size_t));

    size_t i = 0;
    size_t j = 0;
    size_t total_num = 0;
    size_t block_num = 0;
    size_t thread_num = 0;

    for(i=0;i<L;i++){
        total_num = degree;
        thread_num = total_num;
        block_num = 1;
        /* 初始化 */
        cudaMalloc((void**)&neighbor[i], degree * sizeof(size_t));
        init_size<<<1, degree>>>(neighbor[i]);
        /* 随机数值 */
        for(size_t j=0;j<degree;j++){
            int rr = rand()%R;
            rand_neighbor<<<1, 1>>>(neighbor[i], rr, j, r_num);
        }

        //gpu_change_vec_pointer<<<1,1>>>(gpu_weight, weight[i].gv, i);
        gpu_change_size_pointer<<<1,1>>>(gpu_neighbor, neighbor[i], i);
    }

    cudaMemcpy(cpu_r_num, r_num, R * sizeof(size_t), cudaMemcpyDeviceToHost);
    for(i=0;i<R;i++){
        weight[i] = libstl::vector<FieldT>(cpu_r_num[i]);
        init_vector<<<1,cpu_r_num[i]>>>(weight[i].gv);
        rand_weight<<<1,cpu_r_num[i]>>>(weight[i].gv);
        gpu_change_vec_pointer<<<1,1>>>(gpu_weight, weight[i].gv, i);
        cudaMalloc((void**)&r_neighbor[i], cpu_r_num[i] * sizeof(size_t));
        init_size<<<1, cpu_r_num[i]>>>(r_neighbor[i]);
        gpu_change_size_pointer<<<1,1>>>(gpu_r_neighbor, r_neighbor[i], i);
    }

    cudaMalloc((void**)&now, R * sizeof(size_t));
    init_size<<<1, R>>>(now);

    // for(i=0;i<L;i++){
    //     for(size_t j=0;j<R;j++){
    //         gpu_cal_r_neighbor<<<1, 1>>>(gpu_r_neighbor, neighbor[i], now, i, j);
    //     }
    // }

}


