#include "linear_encode_matrix.cuh"


__global__ void print_gpu_add_R(int *data1, int *data2, int num){
    int i = 0;
    int count = 0;
    for(i=0;i<num;i++){
        // printf("%d ", data1[i]);
        //printf("%d\n", data2[i]);
        if(data1[i+1] != data2[i]){
            count++;
        }
    }
    printf("%d\n", count);
}

__global__ void gpu_write_L_to_R(int *dst, int *source){
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    dst[tid] = source[tid];
}


template<typename FieldT> 
__global__ void gpu_create_weight(libstl::vector<FieldT> *data){
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    (*data)[tid] = FieldT(tid+1);

}


template<typename FieldT> 
__global__ void updata_value_and_col(libstl::vector<FieldT> *d_values, libstl::vector<FieldT> *weights, int *L_to_R, int *d_column_indices, int *gpu_add_R_to_L_num, int i){
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    d_column_indices[gpu_add_R_to_L_num[L_to_R[tid]]] = i;
    (*d_values)[gpu_add_R_to_L_num[L_to_R[tid]]] = (*weights)[tid];
    gpu_add_R_to_L_num[L_to_R[tid]] += 1;
}


/* 构造函数 */
template<typename FieldT> 
linear_encode_matrix<FieldT>::linear_encode_matrix(double alpha, double r, int n0, int cn, int dn, int row){
    this->alpha = alpha;
    this->r = r;
    this->n0 = n0;
    this->cn = cn;
    this->dn = dn;
    this->init_row = row;

    // 生成加密使用的矩阵，并构建大图
    int i = 0, j = 0, k = 0;
    count = 0;
    num_rows = 0;
    num_cols = 0;
    int rrow = row;
    while(rrow > n0){
        rrow = (int )(rrow * alpha);
        count++;
    }

    // 计算每个矩阵的长度L和R
    rrow = row;
    L_c = (int *)malloc(count * sizeof(int));  // 缩小矩阵
    L_d = (int *)malloc(count * sizeof(int));  // 扩大矩阵
    R_c = (int *)malloc(count * sizeof(int));
    R_d = (int *)malloc(count * sizeof(int));
    for(i=0;i<count;i++){
        L_c[i] = rrow;
        R_c[i] = (int )(alpha * L_c[i]);

        L_d[i] = (int )(R_c[i] * r);
        if(i==count-1){
            L_d[i] = R_c[i];
        }
        R_d[i] = (int)(rrow * (r - 1) - L_d[i]);
        rrow = (int)(alpha * rrow);
    }


    add_L_c = (int *)malloc((count+1) * sizeof(int));
    add_L_d = (int *)malloc((count+1) * sizeof(int));
    add_R_c = (int *)malloc((count+1) * sizeof(int));
    add_R_d = (int *)malloc((count+1) * sizeof(int));

    cudaMalloc( (void**)&gpu_add_L_c, (count+1) * sizeof(int));
    cudaMalloc( (void**)&gpu_add_L_d, (count+1) * sizeof(int));
    cudaMalloc( (void**)&gpu_add_R_c, (count+1) * sizeof(int));
    cudaMalloc( (void**)&gpu_add_R_d, (count+1) * sizeof(int));

    add_L_c[0] = 0;
    add_L_d[0] = 0;
    add_R_c[0] = 0;
    add_R_d[0] = 0;
    for(i=1;i<count+1;i++){
        add_L_c[i] = add_L_c[i-1] + L_c[i-1];
        add_R_c[i] = add_R_c[i-1] + R_c[i-1];
        add_L_d[i] = add_L_d[i-1] + L_d[count-i];  // 倒过来
        add_R_d[i] = add_R_d[i-1] + R_d[count-i];  // 倒过来
    }

    cudaMemcpy( gpu_add_L_c, add_L_c, (count+1) * sizeof(int), cudaMemcpyHostToDevice );
    cudaMemcpy( gpu_add_R_c, add_R_c, (count+1) * sizeof(int), cudaMemcpyHostToDevice );
    cudaMemcpy( gpu_add_L_d, add_L_d, (count+1) * sizeof(int), cudaMemcpyHostToDevice );
    cudaMemcpy( gpu_add_R_d, add_R_d, (count+1) * sizeof(int), cudaMemcpyHostToDevice );

    // for(i=0;i<count;i++){
    //     printf("---------------------------\n");
    //     printf("%d\n", L_c[i]);
    //     printf("%d\n", L_d[i]);
    //     printf("%d\n", R_c[i]);
    //     printf("%d\n", R_d[i]);
    // }

    // 计算行和列的总数
    num_rows = add_R_c[count] + add_R_d[count];
    num_cols = add_L_c[count] + add_L_d[count];
    // printf("%d\n", num_rows);
    // printf("%d\n", num_cols);

    // 定义一开始的空间
    L_to_R = (int **)malloc(num_cols * sizeof(int *));
    L_to_R_weight = new libstl::vector<FieldT>[num_cols];
    for(i=0;i<num_cols;i++){
        if(i < add_L_c[count]){
            cudaMalloc( (void**)&L_to_R[i], cn * sizeof(int));
            new (&L_to_R_weight[i]) libstl::vector<FieldT>(cn);
            init_vector<<<1, cn>>>(L_to_R_weight[i].gv);
        }else{
            cudaMalloc( (void**)&L_to_R[i], dn * sizeof(int));
            new (&L_to_R_weight[i]) libstl::vector<FieldT>(dn);
            init_vector<<<1, dn>>>(L_to_R_weight[i].gv);
        }
    }

    R_to_L_num = (int *)malloc(num_rows * sizeof(int));
    add_R_to_L_num = (int *)malloc((num_rows+1) * sizeof(int));
    cudaMalloc( (void**)&d_row_offsets, (num_rows+1) * sizeof(int));
    cudaMalloc( (void**)&gpu_add_R_to_L_num, (num_rows+1) * sizeof(int));

    L_to_R_num = (int *)malloc(num_cols * sizeof(int));
    for(i=0;i<num_rows;i++){
        R_to_L_num[i] = 0;
    }

    // 构造数据
    srand((int)time(NULL));
    // printf("%d\n", num_cols);
    // printf("%d\n", add_L_c[count]);
    // printf("%d\n", add_L_d[count]);
    for(i=0;i<num_cols;i++){
        int degree = 0;
        int R = 0;
        int R_offset = 0;
        if(i < add_L_c[count]){
            degree = cn;
            int inner = i;
            for(j=1;j<count+1;j++){
                if(inner < add_L_c[j]){
                    break;
                }
            }
            R_offset = add_R_c[j-1];
            R = R_c[j-1];
        }else{
            degree = dn;
            int inner = i-add_L_c[count];
            for(j=1;j<count+1;j++){
                if(inner < add_L_d[j]){
                    break;
                }
            }
            R_offset = add_R_c[count] + add_R_d[j-1];
            R = R_d[count-j];
        }

        // 产生每一列的随机
        int *rand_Value;
        int *gpu_rand_Value;
        int same = 0;
        rand_Value = (int *)malloc(degree * sizeof(int));
        cudaMalloc( (void**)&gpu_rand_Value, degree * sizeof(int));
        for(j=0;j<degree;j++){
            int temp_value = rand() % R;
            if(j==0){
                rand_Value[j] = temp_value + R_offset;
                R_to_L_num[temp_value + R_offset] += 1;
            }else{
                for(k=0;k<j-same;k++){
                    if(rand_Value[k] == temp_value + R_offset){  // 如果出现同一条线
                        break;
                    }
                } 
                if(k==j-same){  // 如果没有重复
                    rand_Value[j-same] = temp_value + R_offset;
                    R_to_L_num[temp_value + R_offset] += 1;
                }else{  // 如果出现重复
                    same += 1;
                }
            }
        }

        cudaMemcpy( gpu_rand_Value, rand_Value, (degree-same) * sizeof(int), cudaMemcpyHostToDevice );
        L_to_R_num[i] = degree-same;
        gpu_write_L_to_R<<<1, degree-same>>>(L_to_R[i], gpu_rand_Value);
        gpu_create_weight<<<1, degree-same>>>(L_to_R_weight[i].gv);
    }
    // int count1=0;
    // for(i=0;i<num_rows;i++){
    //     if(R_to_L_num[i] == 0){
    //         count1++;
    //     }
    // }
    // printf("%d\n", count1);
    // int sum1 = 0;
    // int sum2 = 0;
    // for(i=0;i<num_rows;i++){
    //     sum1 += R_to_L_num[i];
    // }
    // for(i=0;i<num_cols;i++){
    //     sum2 += L_to_R_num[i];
    // }
    // printf("%d\n", sum1);
    // printf("%d\n", sum2);
    // 计算spmv的offset
    add_R_to_L_num[0] = 0;
    for(i=1;i<num_rows+1;i++){
        add_R_to_L_num[i] = add_R_to_L_num[i-1] + R_to_L_num[i-1];
    }
    cudaMemcpy(d_row_offsets, add_R_to_L_num, (num_rows+1) * sizeof(int), cudaMemcpyHostToDevice );
    cudaMemcpy(gpu_add_R_to_L_num, add_R_to_L_num, (num_rows+1) * sizeof(int), cudaMemcpyHostToDevice );


    // 计算d_value和对应的列
    new (&d_values) libstl::vector<FieldT>(add_R_to_L_num[num_rows]);
    cudaMalloc( (void**)&d_column_indices, add_R_to_L_num[num_rows] * sizeof(int));
    
    for(i=0;i<num_cols;i++){
        updata_value_and_col<<<1, L_to_R_num[i]>>>(d_values.gv, L_to_R_weight[i].gv, L_to_R[i], d_column_indices, gpu_add_R_to_L_num, i);
    }

    //print_gpu_add_R<<<1,1>>>(d_row_offsets, gpu_add_R_to_L_num, num_rows);

    // 定义输入和输出数据
    new (&data_in) libstl::vector<FieldT>(num_cols);
    new (&temp) libstl::vector<FieldT>(num_cols);
    new (&data_out) libstl::vector<FieldT>(num_rows);
    int thread_num = 32;
    int block_num = num_cols / thread_num;
    if(num_cols % thread_num!=0){
        block_num += 1;
    }
    init_vector<<<block_num, thread_num>>>(data_in.gv);
    init_vector<<<block_num, thread_num>>>(temp.gv);
    block_num = num_rows / thread_num;
    if(num_rows % thread_num!=0){
        block_num += 1;
    }
    init_vector<<<block_num, thread_num>>>(data_out.gv);

    new (&x) libstl::vector<FieldT>(add_L_c[count]);
    thread_num = 32;
    block_num = add_L_c[count] / thread_num;
    if(add_L_c[count] % thread_num!=0){
        block_num += 1;
    }
    init_vector<<<block_num, thread_num>>>(x.gv);

    new (&encode_res) libstl::vector<FieldT>((int )(L_c[0] * r));


}




/* encode --todo*/

template<typename FieldT> 
__global__ void gpu_copy_data_in_to_x(libstl::vector<FieldT> *dst, libstl::vector<FieldT> *source){
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    (*dst)[tid] = (*source)[tid];
}


template<typename FieldT> 
__global__ void gpu_read_encode_data(libstl::vector<FieldT> *dst, libstl::vector<FieldT> *source){
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    (*dst)[tid] = (*source)[tid];
}

template<typename FieldT> 
__global__ void gpu_updata_temp_and_encode_res(
    libstl::vector<FieldT> *temp, libstl::vector<FieldT> *encode_res, 
    libstl::vector<FieldT> *data_in, libstl::vector<FieldT> *data_out, libstl::vector<FieldT> *x, 
    int *gpu_add_L_c, int *gpu_add_L_d, int *gpu_add_R_c, int *gpu_add_R_d,
    int total_num, int count
){
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if(tid < total_num){
        if(tid < gpu_add_R_c[count]){
            (*temp)[tid + gpu_add_L_c[1]] = (*data_out)[tid];
        }else if(tid < gpu_add_R_c[count] + gpu_add_L_d[count] - gpu_add_L_d[1]){
            // 合并写到temp中
            int inner = tid - gpu_add_R_c[count];
            int i = 0;
            for(i=1;i<count;i++){
                int all_num = gpu_add_L_c[count]-gpu_add_L_c[count-i] + gpu_add_L_d[i]-gpu_add_L_d[0] + gpu_add_R_d[i]-gpu_add_R_d[0];
                if(inner < all_num){
                    break;
                }
            }
            int inn = inner - (gpu_add_L_c[count]-gpu_add_L_c[count-i+1] + gpu_add_L_d[i-1]-gpu_add_L_d[0] + gpu_add_R_d[i-1]-gpu_add_R_d[0]);
            if(inn < gpu_add_L_c[count-i+1] - gpu_add_L_c[count-i]){
                (*temp)[gpu_add_L_c[count] + gpu_add_L_d[i] + inn] = (*x)[gpu_add_L_c[count-i] + inn];
            }else if(inn < gpu_add_L_c[count-i+1] - gpu_add_L_c[count-i] + gpu_add_L_d[i] - gpu_add_L_d[i-1]){
                int inn2 = inn - (gpu_add_L_c[count-i+1] - gpu_add_L_c[count-i]) + gpu_add_L_d[i-1] + gpu_add_L_c[count];
                (*temp)[gpu_add_L_c[count] + gpu_add_L_d[i] + inn] = (*data_in)[inn2];
            }else{
                int inn2 = inn - (gpu_add_L_c[count-i+1] - gpu_add_L_c[count-i] + gpu_add_L_d[i] - gpu_add_L_d[i-1]) + gpu_add_R_d[i-1] + gpu_add_R_c[count];
                (*temp)[gpu_add_L_c[count] + gpu_add_L_d[i] + inn] = (*data_out)[inn2];
            }

        }else{
            // 合并写到encode_res中
            int inner = tid - (gpu_add_R_c[count] + gpu_add_L_d[count] - gpu_add_L_d[1]);
            if(inner < gpu_add_L_c[1]){
                (*encode_res)[inner] = (*x)[inner];
            }else if(inner < gpu_add_L_c[1] + gpu_add_L_d[count] - gpu_add_L_d[count-1]){
                int inn = inner-gpu_add_L_c[1] + gpu_add_L_d[count-1] + gpu_add_L_c[count];
                (*encode_res)[inner] = (*data_in)[inn];
            }else{
                int inn = inner - (gpu_add_L_c[1] + gpu_add_L_d[count] - gpu_add_L_d[count-1]) + gpu_add_R_d[count-1] + gpu_add_R_c[count];
                (*encode_res)[inner] = (*data_out)[inn];
            }

        }
    }
}


template<typename FieldT> 
__global__ void gpu_change_pointer(libstl::vector<FieldT> *p1, libstl::vector<FieldT> *p2){
    libstl::vector<FieldT> *temp = p1;
    p1 = p2;
    p2 = temp;
}

template<typename FieldT> 
__global__ void gpu_cal_mat_mul(libstl::vector<FieldT> *data_out, libstl::vector<FieldT> *data_in, libstl::vector<FieldT> *d_values, int *d_row_offsets, int *d_column_indices, int total_num){
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    FieldT temp = FieldT(0);
    if(tid < total_num){
        int num = d_row_offsets[tid+1] - d_row_offsets[tid];
        for(int i=0;i<num;i++){
            temp += (*data_in)[d_column_indices[d_row_offsets[tid]+i]] * (*d_values)[d_row_offsets[tid]+i];
        }
        (*data_out)[tid] = temp;
    }
}


template<typename FieldT> 
libstl::vector<FieldT> linear_encode_matrix<FieldT>::encode(libstl::vector<FieldT> data){
    /* 将数据读到data_in中 */
    int i = 0;
    int total_num = L_c[0];
    int thread_num = 32;
    int block_num = total_num / thread_num;
    gpu_read_encode_data<<<block_num, thread_num>>>(data_in.gv, data.gv);

    /* 矩阵乘法 */

    size_t bytes = 0;
    void* storage = libstl::alg_spmv(data_out, data_in, d_values, d_row_offsets, d_column_indices, num_rows, num_cols, add_R_to_L_num[num_rows], bytes);
    libstl::alg_spmv(data_out, data_in, d_values, d_row_offsets, d_column_indices, num_rows, num_cols, add_R_to_L_num[num_rows], storage, bytes);
    // total_num = num_rows;
    // thread_num = 32;
    // block_num = total_num / thread_num;
    // if(total_num % thread_num!=0){
    //     block_num += 1;
    // }
    // gpu_cal_mat_mul<<<block_num, thread_num>>>(data_out.gv, data_in.gv, d_values.gv, d_row_offsets, d_column_indices, total_num);

    /* 数据处理 */
    // 更新x----- 应该在cpu里面更新
    thread_num = 32;
    block_num = add_L_c[count] / thread_num;
    if(add_L_c[count] % thread_num!=0){
        block_num += 1;
    }
    gpu_copy_data_in_to_x<<<block_num, thread_num>>>(x.gv, data_in.gv);

    // 根据x data_in data_out三者来更新下一个循环的数据以及encode的输出
    // 这里先写到temp中，然后data_in和temp在进行交换
    total_num = num_cols - L_c[0] + (int )(L_c[0] * r);
    thread_num = 32;
    block_num = total_num / thread_num;
    if(total_num % thread_num!=0){
        block_num += 1;
    }
    gpu_updata_temp_and_encode_res<<<block_num, thread_num>>>(
        temp.gv, encode_res.gv, data_in.gv, data_out.gv, x.gv,
        gpu_add_L_c, gpu_add_L_d, gpu_add_R_c, gpu_add_R_d,
        total_num, count
    );

    // 交换temp和data_in的指针
    libstl::vector<FieldT> t;
    t = temp;
    temp = data_in;
    data_in = t;
    // gpu_change_pointer<<<1,1>>>(data_in.gv, temp.gv);

    // test1<<<1,1>>>(data_in.gv);

    // test4<<<1,1>>>(data_in.gv, gpu_add_L_c, gpu_add_L_d, count);

    return encode_res;


}
