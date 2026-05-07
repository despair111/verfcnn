#include "pipeline_linear_encode.cuh"


/*  -----------------------------------------------------------      */

// template<typename FieldT>
// __global__ void gpu_init_d_values(libstl::vector<FieldT>* data, size_t total_num){
//     size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
//     if(idx < total_num){
//         (*data)[idx] = FieldT::from(idx+1);
//     }
// }

// __global__ void gpu_init_d_column_indices(int *data, size_t total_num, size_t degree){
//     size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
//     if(idx < total_num){
//         data[idx] = idx % degree;
//     }
// }

// __global__ void gpu_init_d_row_offsets(int *data, size_t total_num, size_t degree){
//     size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
//     if(idx < total_num){
//         data[idx] = idx * degree;
//     }
// }

template<typename FieldT>
__global__ void gpu_change_FieldT_point(libstl::vector<FieldT>* src, libstl::vector<FieldT> *dst, size_t idx){
    dst[idx].gv = src;
}

__global__ void gpu_change_point(int* src, int **dst, size_t idx){
    dst[idx] = src;
}



template<typename FieldT> 
pipeline_linear_encode<FieldT>::pipeline_linear_encode(size_t n, size_t n0, double alpha, double r, size_t cn, size_t dn, size_t max_bsz){
    this->n = n;
    this->n0 = n0;
    this->alpha = alpha;
    this->r = r;
    this->cn = cn;
    this->dn = dn;
    this->max_bsz = max_bsz;

    count = 0;
    size_t num = n;
    while(num > n0){
        num = (size_t)(num * alpha);
        count += 1;
    }

    L = (size_t *)malloc(2*count*sizeof(size_t));
    R = (size_t *)malloc(2*count*sizeof(size_t));
    cudaMalloc((void**)&(gpu_L), (2*count) * sizeof(size_t));
    cudaMalloc((void**)&(gpu_R), (2*count) * sizeof(size_t));

    res = (libstl::vector<FieldT> *)malloc(2*2*count*sizeof(libstl::vector<FieldT>));

    num = n;
    for(int i=0;i<count;i++){
        L[i] = num;
        R[i] = (size_t)(num * alpha);

        new (&(res[i])) libstl::vector<FieldT>(R[i] * max_bsz);
        new (&(res[i + 2*count])) libstl::vector<FieldT>(R[i] * max_bsz);

        if(i == count-1){
            L[2*count-1-i] = R[i];
        }else{
            L[2*count-1-i] = (size_t)(r * R[i]);
        }

        R[2*count-1-i] = (size_t)(num * (r - 1) - L[2*count-1-i]);

        new (&(res[2*count-1-i])) libstl::vector<FieldT>((R[2*count-1-i] + L[2*count-1-i] + num) * max_bsz);
        new (&(res[2*2*count-1-i])) libstl::vector<FieldT>((R[2*count-1-i] + L[2*count-1-i] + num) * max_bsz);

        num = R[i];
    }

    cudaMemcpy(gpu_L, L, (2*count)*sizeof(size_t), cudaMemcpyHostToDevice);
    cudaMemcpy(gpu_R, R, (2*count)*sizeof(size_t), cudaMemcpyHostToDevice);

    pre_L = (size_t *)malloc((2*count+1)*sizeof(size_t));
    pre_R = (size_t *)malloc((2*count+1)*sizeof(size_t));
    cudaMalloc((void**)&(gpu_pre_L), (2*count+1) * sizeof(size_t));
    cudaMalloc((void**)&(gpu_pre_R), (2*count+1) * sizeof(size_t));

    pre_L[0] = 0;
    pre_R[0] = 0;
    for(int i=0;i<2*count;i++){
        pre_L[i+1] = pre_L[i] + L[i];
        pre_R[i+1] = pre_R[i] + R[i];
        // printf("%d %d\n", L[i], pre_L[i+1]);
        // printf("%d %d\n", R[i], pre_R[i+1]);
    }
// L 
// 2048 2048
// 487 2535
// 115 2650
// 27 2677
// 6 2683
// 46 2729
// 197 2926
// 837 3763

// R
// 487 487
// 115 602
// 27 629
// 6 635
// 13 648
// 36 684
// 153 837
// 637 1474

// 487 602 629 635 681 878 1715 

    cudaMemcpy(gpu_pre_L, pre_L, (2*count+1)*sizeof(size_t), cudaMemcpyHostToDevice);
    cudaMemcpy(gpu_pre_R, pre_R, (2*count+1)*sizeof(size_t), cudaMemcpyHostToDevice);

    // test7<<<1,1>>>(gpu_pre_L);

    d_values = (libstl::vector<FieldT> *)malloc(2*count*sizeof(libstl::vector<FieldT>));
    d_row_offsets = (int **)malloc(2*count*sizeof(int *));
    d_column_indices = (int **)malloc(2*count*sizeof(int *));

    nonzero = (size_t *)malloc(2*count*sizeof(size_t));

    size_t degree = 0;
    size_t total_degree = 0;
    size_t total_num = 0;
    size_t block_num = 0;
    size_t thread_num = 0;
    for(int i=0;i<2*count;i++){
        if(i < count){
            degree = cn;
        }else{
            degree = dn;
        }
        if(degree > R[i]){
            degree = R[i];
        }
        total_degree = L[i] * degree;
        degree = (size_t)(total_degree/R[i]);
        nonzero[i] = R[i]*degree;
        new (&(d_values[i])) libstl::vector<FieldT>(R[i]*degree);
        cudaMalloc((void**)&(d_row_offsets[i]), (R[i]+1) * sizeof(int));
        cudaMalloc((void**)&(d_column_indices[i]), R[i]*degree * sizeof(int));

        total_num = R[i]*degree;
        thread_num = 32;
        block_num = total_num / thread_num;
        if(total_num % thread_num != 0){
            block_num += 1;
        }
        gpu_init_d_values<<<block_num, thread_num>>>(d_values[i].gv, total_num);

        gpu_init_d_column_indices<<<block_num, thread_num>>>(d_column_indices[i], total_num, degree);

        total_num = R[i] + 1;
        thread_num = 32;
        block_num = total_num / thread_num;
        if(total_num % thread_num != 0){
            block_num += 1;
        }
        gpu_init_d_row_offsets<<<block_num, thread_num>>>(d_row_offsets[i], total_num, degree);

    }

    cudaMalloc((void**)&(gpu_res), 2 * 2 * count * sizeof(libstl::vector<FieldT>));
    cudaMalloc((void**)&(gpu_d_values), 2 * count * sizeof(libstl::vector<FieldT>));
    cudaMalloc((void**)&(gpu_d_row_offsets), 2 * count * sizeof(int *));
    cudaMalloc((void**)&(gpu_d_column_indices), 2 * count * sizeof(int *));

    for(int i=0;i<2*count;i++){
        gpu_change_FieldT_point<<<1,1>>>(res[i].gv, gpu_res, i);
        gpu_change_FieldT_point<<<1,1>>>(d_values[i].gv, gpu_d_values, i);
        gpu_change_point<<<1,1>>>(d_row_offsets[i], gpu_d_row_offsets, i);
        gpu_change_point<<<1,1>>>(d_column_indices[i], gpu_d_column_indices, i);
    }


    for(int i=2*count;i<4*count;i++){
        gpu_change_FieldT_point<<<1,1>>>(res[i].gv, gpu_res, i);
    }

    // test5<<<1,1>>>(gpu_res);
    // test6<<<1,1>>>(gpu_d_row_offsets);

    flag = 0;

}




/*  -----------------------------------------------------------      */


template<typename FieldT>
__global__ void gpu_pipeline_linear_encode_trans(
    libstl::vector<FieldT> *input, libstl::vector<FieldT> *output, libstl::vector<FieldT> *output_trans,
    size_t *gpu_L, size_t *gpu_R, size_t *gpu_pre_L, size_t *gpu_pre_R,
    libstl::vector<FieldT> *gpu_res, libstl::vector<FieldT> *gpu_d_values,
    int **gpu_d_row_offsets, int **gpu_d_column_indices, size_t total_num, size_t count, size_t bsz, size_t flag
){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < total_num){
        size_t level = 0;
        size_t pre = gpu_pre_R[level] * bsz;
        size_t after = gpu_pre_R[level + 1] * bsz;
        // if(idx == 10725375){
        //     printf("%d\n", int(after/bsz));
        // }
        while(!(idx >= pre && idx < after)){
            level += 1;
            pre = after;
            if(level < count){
                after = gpu_pre_R[level + 1] * bsz;
            }else{
                after = gpu_pre_R[level + 1] * bsz + gpu_pre_L[level+1] * bsz - gpu_pre_L[2*count-1-level] * bsz;
            }
            // if(idx == 10725375){
            //     printf("%d\n", int(after/bsz));
            // }
        }
        size_t count_idx = idx - pre;
        size_t one_batch = gpu_R[level];
        if(level >= count){
            one_batch += (gpu_L[level] + gpu_L[2*count-1-level]);
        }
        size_t bsz_idx = count_idx / one_batch;
        size_t inner_idx = count_idx % one_batch;
        size_t src_res_offset = flag * 2 * count;
        size_t dst_res_offset = (1-flag) * 2 * count;
        // size_t src_res_offset = 0;
        // size_t dst_res_offset = 0;
        if(level < count){   // 只写入 R[level] 即可
            if(level == 0){  // input
                FieldT tmp = FieldT::zero();
                for(int i=0;i<gpu_d_row_offsets[level][inner_idx+1]-gpu_d_row_offsets[level][inner_idx];i++){
                    int place = gpu_d_row_offsets[level][inner_idx] + i;
                    tmp = tmp + (*gpu_d_values[level].gv)[place] * (*input)[gpu_d_column_indices[level][place] + bsz_idx * gpu_L[level]];
                }
                (*(gpu_res[dst_res_offset + level].gv))[bsz_idx * one_batch + inner_idx] = tmp;
            }else{   // gpu_res[src_res_offset + level]
                FieldT tmp = FieldT::zero();
                for(int i=0;i<gpu_d_row_offsets[level][inner_idx+1]-gpu_d_row_offsets[level][inner_idx];i++){
                    int place = gpu_d_row_offsets[level][inner_idx] + i;
                    tmp = tmp + (*gpu_d_values[level].gv)[place] * (*gpu_res[src_res_offset + level - 1].gv)[gpu_d_column_indices[level][place] + bsz_idx * gpu_L[level]];
                }
                (*(gpu_res[dst_res_offset + level].gv))[bsz_idx * one_batch + inner_idx] = tmp;
            }

        }else{  // 需要写入L[2*count-1-level]  L[level] R[level]
            if(level == 2*count-1){   // input output   output_trans
                if(inner_idx < gpu_L[2*count-1-level]){
                    FieldT tmp = (*input)[inner_idx + bsz_idx * gpu_L[2*count-1-level]];
                    (*output)[inner_idx + bsz_idx * one_batch] = tmp;
                    (*output_trans)[bsz_idx + inner_idx * gpu_L[0]] = tmp;
                }else if(inner_idx < gpu_L[2*count-1-level] + gpu_L[level]){
                    size_t inner_idx_2 = inner_idx - gpu_L[2*count-1-level];
                    FieldT tmp = (*gpu_res[src_res_offset + level - 1].gv)[inner_idx_2 + bsz_idx * gpu_L[level]];
                    (*output)[inner_idx + bsz_idx * one_batch] = tmp;
                    (*output_trans)[bsz_idx + inner_idx * gpu_L[0]] = tmp;
                }else{
                    FieldT tmp = FieldT::zero();
                    size_t inner_idx_3 = inner_idx - gpu_L[2*count-1-level] - gpu_L[level];
                    for(int i=0;i<gpu_d_row_offsets[level][inner_idx_3+1]-gpu_d_row_offsets[level][inner_idx_3];i++){
                        int place = gpu_d_row_offsets[level][inner_idx_3] + i;
                        tmp = tmp + (*gpu_d_values[level].gv)[place] * (*gpu_res[src_res_offset + level-1].gv)[gpu_d_column_indices[level][place] + bsz_idx * gpu_L[level]];
                    }
                    (*output)[inner_idx + bsz_idx * one_batch] = tmp;
                    (*output_trans)[bsz_idx + inner_idx * gpu_L[0]] = tmp;
                }
            }else{
                if(inner_idx < gpu_L[2*count-1-level]){
                    (*gpu_res[dst_res_offset + level].gv)[inner_idx + bsz_idx * one_batch] = (*gpu_res[src_res_offset + 2*count-1-level-1].gv)[inner_idx + bsz_idx * gpu_L[2*count-1-level]];
                }else if(inner_idx < gpu_L[2*count-1-level] + gpu_L[level]){
                    size_t inner_idx_2 = inner_idx - gpu_L[2*count-1-level];
                    (*gpu_res[dst_res_offset + level].gv)[inner_idx + bsz_idx * one_batch] = (*gpu_res[src_res_offset + level - 1].gv)[inner_idx_2 + bsz_idx * gpu_L[level]];
                }else{
                    FieldT tmp = FieldT::zero();
                    size_t inner_idx_3 = inner_idx - gpu_L[2*count-1-level] - gpu_L[level];
                    for(int i=0;i<gpu_d_row_offsets[level][inner_idx_3+1]-gpu_d_row_offsets[level][inner_idx_3];i++){
                        int place = gpu_d_row_offsets[level][inner_idx_3] + i;
                        tmp = tmp + (*gpu_d_values[level].gv)[place] * (*gpu_res[src_res_offset + level-1].gv)[gpu_d_column_indices[level][place] + bsz_idx * gpu_L[level]];
                    }
                    (*gpu_res[dst_res_offset + level].gv)[inner_idx + bsz_idx * one_batch] = tmp;
                }
            }
        }


    }
}

template<typename FieldT> 
void pipeline_linear_encode<FieldT>::encode(
    libstl::vector<FieldT> data, size_t batch_size, libstl::vector<FieldT> output, libstl::vector<FieldT> output_trans
){
    size_t total_num = (pre_L[2*count] + pre_R[2*count]) * batch_size;
    // printf("%d\n", (int)total_num); // 10725376
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    if(total_num % thread_num != 0){
        block_num += 1;
    }
    // printf("%d\n", (int)count);
    gpu_pipeline_linear_encode_trans<<<block_num, thread_num>>>(data.gv, output.gv, output_trans.gv, gpu_L, gpu_R, gpu_pre_L, gpu_pre_R, gpu_res, gpu_d_values, gpu_d_row_offsets, gpu_d_column_indices, total_num, count, batch_size, flag);
    flag = 1-flag;
    
}


/*  -----------------------------------------------------------      */

template<typename FieldT>
__global__ void gpu_pipeline_linear_encode(
    libstl::vector<FieldT> *input, libstl::vector<FieldT> *output,
    size_t *gpu_L, size_t *gpu_R, size_t *gpu_pre_L, size_t *gpu_pre_R,
    libstl::vector<FieldT> *gpu_res, libstl::vector<FieldT> *gpu_d_values,
    int **gpu_d_row_offsets, int **gpu_d_column_indices, size_t total_num, size_t count, size_t bsz, size_t flag
){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < total_num){
        size_t level = 0;
        size_t pre = gpu_pre_R[level] * bsz;
        size_t after = gpu_pre_R[level + 1] * bsz;
        // if(idx == 10725375){
        //     printf("%d\n", int(after/bsz));
        // }
        while(!(idx >= pre && idx < after)){
            level += 1;
            pre = after;
            if(level < count){
                after = gpu_pre_R[level + 1] * bsz;
            }else{
                after = gpu_pre_R[level + 1] * bsz + gpu_pre_L[level+1] * bsz - gpu_pre_L[2*count-1-level] * bsz;
            }
            // if(idx == 10725375){
            //     printf("%d\n", int(after/bsz));
            // }
        }
        size_t count_idx = idx - pre;
        size_t one_batch = gpu_R[level];
        if(level >= count){
            one_batch += (gpu_L[level] + gpu_L[2*count-1-level]);
        }
        size_t bsz_idx = count_idx / one_batch;
        size_t inner_idx = count_idx % one_batch;
        size_t src_res_offset = flag * 2 * count;
        size_t dst_res_offset = (1-flag) * 2 * count;
        // size_t src_res_offset = 0;
        // size_t dst_res_offset = 0;
        if(level < count){   // 只写入 R[level] 即可
            if(level == 0){  // input
                FieldT tmp = FieldT::zero();
                for(int i=0;i<gpu_d_row_offsets[level][inner_idx+1]-gpu_d_row_offsets[level][inner_idx];i++){
                    int place = gpu_d_row_offsets[level][inner_idx] + i;
                    tmp = tmp + (*gpu_d_values[level].gv)[place] * (*input)[gpu_d_column_indices[level][place] + bsz_idx * gpu_L[level]];
                }
                (*(gpu_res[dst_res_offset + level].gv))[bsz_idx * one_batch + inner_idx] = tmp;
            }else{   // gpu_res[src_res_offset + level]
                FieldT tmp = FieldT::zero();
                for(int i=0;i<gpu_d_row_offsets[level][inner_idx+1]-gpu_d_row_offsets[level][inner_idx];i++){
                    int place = gpu_d_row_offsets[level][inner_idx] + i;
                    tmp = tmp + (*gpu_d_values[level].gv)[place] * (*gpu_res[src_res_offset + level - 1].gv)[gpu_d_column_indices[level][place] + bsz_idx * gpu_L[level]];
                }
                (*(gpu_res[dst_res_offset + level].gv))[bsz_idx * one_batch + inner_idx] = tmp;
            }

        }else{  // 需要写入L[2*count-1-level]  L[level] R[level]
            if(level == 2*count-1){   // input output   output_trans
                if(inner_idx < gpu_L[2*count-1-level]){
                    FieldT tmp = (*input)[inner_idx + bsz_idx * gpu_L[2*count-1-level]];
                    (*output)[inner_idx + bsz_idx * one_batch] = tmp;
                }else if(inner_idx < gpu_L[2*count-1-level] + gpu_L[level]){
                    size_t inner_idx_2 = inner_idx - gpu_L[2*count-1-level];
                    FieldT tmp = (*gpu_res[src_res_offset + level - 1].gv)[inner_idx_2 + bsz_idx * gpu_L[level]];
                    (*output)[inner_idx + bsz_idx * one_batch] = tmp;
                }else{
                    FieldT tmp = FieldT::zero();
                    size_t inner_idx_3 = inner_idx - gpu_L[2*count-1-level] - gpu_L[level];
                    for(int i=0;i<gpu_d_row_offsets[level][inner_idx_3+1]-gpu_d_row_offsets[level][inner_idx_3];i++){
                        int place = gpu_d_row_offsets[level][inner_idx_3] + i;
                        tmp = tmp + (*gpu_d_values[level].gv)[place] * (*gpu_res[src_res_offset + level-1].gv)[gpu_d_column_indices[level][place] + bsz_idx * gpu_L[level]];
                    }
                    (*output)[inner_idx + bsz_idx * one_batch] = tmp;
                }
            }else{
                if(inner_idx < gpu_L[2*count-1-level]){
                    (*gpu_res[dst_res_offset + level].gv)[inner_idx + bsz_idx * one_batch] = (*gpu_res[src_res_offset + 2*count-1-level-1].gv)[inner_idx + bsz_idx * gpu_L[2*count-1-level]];
                }else if(inner_idx < gpu_L[2*count-1-level] + gpu_L[level]){
                    size_t inner_idx_2 = inner_idx - gpu_L[2*count-1-level];
                    (*gpu_res[dst_res_offset + level].gv)[inner_idx + bsz_idx * one_batch] = (*gpu_res[src_res_offset + level - 1].gv)[inner_idx_2 + bsz_idx * gpu_L[level]];
                }else{
                    FieldT tmp = FieldT::zero();
                    size_t inner_idx_3 = inner_idx - gpu_L[2*count-1-level] - gpu_L[level];
                    for(int i=0;i<gpu_d_row_offsets[level][inner_idx_3+1]-gpu_d_row_offsets[level][inner_idx_3];i++){
                        int place = gpu_d_row_offsets[level][inner_idx_3] + i;
                        tmp = tmp + (*gpu_d_values[level].gv)[place] * (*gpu_res[src_res_offset + level-1].gv)[gpu_d_column_indices[level][place] + bsz_idx * gpu_L[level]];
                    }
                    (*gpu_res[dst_res_offset + level].gv)[inner_idx + bsz_idx * one_batch] = tmp;
                }
            }
        }


    }
}


template<typename FieldT> 
void pipeline_linear_encode<FieldT>::encode(
    libstl::vector<FieldT> data, size_t batch_size, libstl::vector<FieldT> output
){
    size_t total_num = (pre_L[2*count] + pre_R[2*count]);
    total_num *= batch_size;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    if(total_num % thread_num != 0){
        block_num += 1;
    }
    gpu_pipeline_linear_encode<<<block_num, thread_num>>>(data.gv, output.gv, gpu_L, gpu_R, gpu_pre_L, gpu_pre_R, gpu_res, gpu_d_values, gpu_d_row_offsets, gpu_d_column_indices, total_num, count, batch_size, flag);
    flag = 1-flag;
    
}


/*  -----------------------------------------------------------      */


