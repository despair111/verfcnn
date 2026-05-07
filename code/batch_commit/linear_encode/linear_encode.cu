#include "linear_encode.cuh"

/*  -----------------------------------------------------------      */

template<typename FieldT>
__global__ void gpu_init_d_values(libstl::vector<FieldT>* data, size_t total_num){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < total_num){
        (*data)[idx] = FieldT::from(idx+1);
    }
}

__global__ void gpu_init_d_column_indices(int *data, size_t total_num, size_t degree){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < total_num){
        data[idx] = idx % degree;
    }
}

__global__ void gpu_init_d_row_offsets(int *data, size_t total_num, size_t degree){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < total_num){
        data[idx] = idx * degree;
    }
}



template<typename FieldT> 
linear_encode<FieldT>::linear_encode(size_t n, size_t n0, double alpha, double r, size_t cn, size_t dn, size_t max_bsz){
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

    res = (libstl::vector<FieldT> *)malloc(2*count*sizeof(libstl::vector<FieldT>));
    // printf("%d\n",(int)count);
    num = n;
    for(int i=0;i<count;i++){
        L[i] = num;
        R[i] = (size_t)(num * alpha);

        new (&(res[i])) libstl::vector<FieldT>(R[i] * max_bsz);

        if(i == count-1){
            L[2*count-1-i] = R[i];
        }else{
            L[2*count-1-i] = (size_t)(r * R[i]);
        }

        R[2*count-1-i] = (size_t)(num * (r - 1) - L[2*count-1-i]);

        // new (&(res[2*count-1-i])) libstl::vector<FieldT>(r * num * max_bsz);
        new (&(res[2*count-1-i])) libstl::vector<FieldT>((R[2*count-1-i] + L[2*count-1-i] + num) * max_bsz);
        // printf("%d\n",(int)(R[2*count-1-i] + L[2*count-1-i] + num));

        num = R[i];
    }

    d_values = (libstl::vector<FieldT> *)malloc(2*count*sizeof(libstl::vector<FieldT>));
    // d_row_offsets = (libstl::vector<FieldT> *)malloc(2*count*sizeof(libstl::vector<FieldT>));
    // d_column_indices = (libstl::vector<FieldT> *)malloc(2*count*sizeof(libstl::vector<FieldT>));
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
        // new (&(d_row_offsets[i])) libstl::vector<FieldT>(R[i]);
        // new (&(d_column_indices[i])) libstl::vector<FieldT>(R[i]*degree);
        cudaMalloc((void**)&(d_row_offsets[i]), (R[i]+1) * sizeof(int));
        cudaMalloc((void**)&(d_column_indices[i]), R[i]*degree * sizeof(int));

        total_num = R[i]*degree;
        thread_num = 32;
        block_num = total_num / thread_num;
        if(total_num % thread_num != 0){
            block_num += 1;
        }
        gpu_init_d_values<<<block_num, thread_num>>>(d_values[i].gv, total_num);
        // test1<<<1,1>>>(d_values[i].gv);

        gpu_init_d_column_indices<<<block_num, thread_num>>>(d_column_indices[i], total_num, degree);

        total_num = R[i] + 1;
        thread_num = 32;
        block_num = total_num / thread_num;
        if(total_num % thread_num != 0){
            block_num += 1;
        }
        gpu_init_d_row_offsets<<<block_num, thread_num>>>(d_row_offsets[i], total_num, degree);

    }

}


/*  -----------------------------------------------------------      */

template<typename FieldT> 
void linear_encode<FieldT>::free(){
    for(int i=0;i<2*count;i++){
        d_values[i].free();
        res[i].free();

        cudaFree(d_row_offsets[i]);
        d_row_offsets[i] = nullptr;
        cudaFree(d_column_indices[i]);
        d_column_indices[i] = nullptr;

    }



}

/*  -----------------------------------------------------------      */

template<typename FieldT>
__global__ void gpu_cal_mat_mul(
    libstl::vector<FieldT> *data_after, libstl::vector<FieldT> *data_out, libstl::vector<FieldT> *data_in, libstl::vector<FieldT> *d_values, 
    int *d_row_offsets, int *d_column_indices, size_t effect_num, size_t one_batch, size_t num, size_t offset_after, size_t offset_out, size_t offset_in
){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < effect_num){
        size_t batch_idx = idx / one_batch;
        size_t inner_idx = idx % one_batch;
        if(inner_idx < num){
            (*data_after)[batch_idx * offset_after + inner_idx] = (*data_in)[batch_idx * offset_in + inner_idx];
        }else{
            FieldT res = FieldT::zero();
            for(int i=0;i<d_row_offsets[inner_idx-num+1]-d_row_offsets[inner_idx-num];i++){
                int place = d_row_offsets[inner_idx-num] + i;
                res = res + (*data_in)[batch_idx * offset_in + d_column_indices[place]] * (*d_values)[place];
            }
            // printf("%lu\n", res);
            (*data_out)[batch_idx * offset_out + inner_idx-num] = res;
        }
    }

}

template<typename FieldT>
__global__ void gpu_cal_mat_mul_D(
    libstl::vector<FieldT> *data_out, libstl::vector<FieldT> *data_in, libstl::vector<FieldT> *d_values, 
    int *d_row_offsets, int *d_column_indices, size_t effect_num, size_t one_batch, size_t num, size_t start, size_t offset_out, size_t offset_in
){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < effect_num){
        size_t batch_idx = idx / one_batch;
        size_t inner_idx = idx % one_batch;
        if(inner_idx < num){
            (*data_out)[inner_idx + start + batch_idx * offset_out] = (*data_in)[inner_idx + batch_idx * offset_in];
            // (*data_out)[inner_idx + start + batch_idx * offset_out] = FieldT::from(1);
        }else{
            FieldT res = FieldT::zero();
            
            for(int i=0;i<d_row_offsets[inner_idx-num+1]-d_row_offsets[inner_idx-num];i++){
                int place = d_row_offsets[inner_idx-num] + i;
                res = res + (*data_in)[batch_idx * offset_in + d_column_indices[place]] * (*d_values)[place];
            }
            (*data_out)[inner_idx + start + batch_idx * offset_out] = res;
        }
    }
}


// template<typename FieldT>
// __global__ void gpu_cal_mat_mul_exchange(libstl::vector<FieldT> *data_after, libstl::vector<FieldT> *data_out, libstl::vector<FieldT> *data_in, libstl::vector<FieldT> *d_values, int *d_row_offsets, int *d_column_indices, size_t num, size_t total_num){
//     size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
//     if(idx < total_num){
//         if(idx < num){
//             FieldT res = FieldT::zero();
        
//             for(int i=0;i<d_row_offsets[idx+1]-d_row_offsets[idx];i++){
//                 int place = d_row_offsets[idx] + i;
//                 res = res + (*data_in)[d_column_indices[place]] * (*d_values)[place];
//             }
//             (*data_out)[idx] = res;
//         }else{
//             (*data_after)[idx-num] = (*data_in)[idx-num];
//         }
//     }

// }

// template<typename FieldT>
// __global__ void gpu_cal_mat_mul_D_exchange(libstl::vector<FieldT> *data_out, libstl::vector<FieldT> *data_in, libstl::vector<FieldT> *d_values, int *d_row_offsets, int *d_column_indices, size_t start, size_t num, size_t total_num){
//     size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
//     if(idx < total_num){
//         if(idx < num){
//             FieldT res = FieldT::zero();
            
//             for(int i=0;i<d_row_offsets[idx+1]-d_row_offsets[idx];i++){
//                 int place = d_row_offsets[idx] + i;
//                 res = res + (*data_in)[d_column_indices[place]] * (*d_values)[place];
//             }
//             // printf("%lu\n", res);
//             (*data_out)[total_num - num + start + idx] = res;
//         }else{
//             (*data_out)[start + idx - num] = (*data_in)[idx - num];
//         }
//     }
// }


template<typename FieldT> 
__global__ void gpu_read_data(libstl::vector<FieldT>* dst, libstl::vector<FieldT>* src, size_t total_num){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < total_num){
        (*dst)[idx] = (*src)[idx];
    }
}

template<typename FieldT> 
void linear_encode<FieldT>::encode(libstl::vector<FieldT> data, size_t batch_size, libstl::vector<FieldT> output){
    size_t total_num = 0;
    size_t block_num = 0;
    size_t thread_num = 0;

    if(count == 0){
        total_num = n * batch_size;
        thread_num = 32;
        block_num = total_num / thread_num;
        if(total_num % thread_num != 0){
            block_num += 1;
        }
        gpu_read_data<<<block_num, thread_num>>>(data.gv, output.gv, total_num);
    }

    for(int i=0;i<2*count;i++){
        if(i < count){
            total_num = (R[i] + L[i])*batch_size;
            thread_num = 32;
            block_num = total_num / thread_num;
            if(total_num % thread_num != 0){
                block_num += 1;
            }
            if(i == 0){
                size_t offset_after = L[i] * 2;
                size_t offset_out = R[i]; 
                size_t offset_in = L[i];
                gpu_cal_mat_mul<<<block_num, thread_num>>>(output.gv, res[i].gv, data.gv, d_values[i].gv, d_row_offsets[i], d_column_indices[i], total_num, R[i] + L[i], L[i], offset_after, offset_out, offset_in);
                // gpu_cal_mat_mul_exchange<<<block_num, thread_num>>>(res[2*count-1-i].gv, res[i].gv, data.gv, d_values[i].gv, d_row_offsets[i], d_column_indices[i], R[i], total_num);
            }else{
                size_t offset_after = L[i] + L[2*count-1-i] + R[2*count-1-i];
                size_t offset_out = R[i]; 
                size_t offset_in = L[i];
                gpu_cal_mat_mul<<<block_num, thread_num>>>(res[2*count-1-i].gv, res[i].gv, res[i-1].gv, d_values[i].gv, d_row_offsets[i], d_column_indices[i], total_num, R[i] + L[i], L[i], offset_after, offset_out, offset_in);
                // gpu_cal_mat_mul_exchange<<<block_num, thread_num>>>(res[2*count-1-i].gv, res[i].gv, res[i-1].gv, d_values[i].gv, d_row_offsets[i], d_column_indices[i], R[i], total_num);
            }
        }else{
            total_num = (R[i]+L[i])*batch_size;
            thread_num = 32;
            block_num = total_num / thread_num;
            if(total_num % thread_num != 0){
                block_num += 1;
            }
            if(i == 2*count-1){
                size_t start = L[2*count-1-i];
                size_t offset_out = 2 * L[2*count-1-i]; 
                size_t offset_in = L[2*count-i] + L[i-1] + R[i-1];
                gpu_cal_mat_mul_D<<<block_num, thread_num>>>(output.gv, res[i-1].gv, d_values[i].gv, d_row_offsets[i], d_column_indices[i], total_num, R[i]+L[i], L[i], start, offset_out, offset_in);
            }else{
                size_t start = L[2*count-1-i];
                size_t offset_out = L[2*count-1-i] + L[i] + R[i]; 
                size_t offset_in = L[2*count-i] + L[i-1] + R[i-1];
                if(i == count){
                    offset_in = R[i-1];
                }
                gpu_cal_mat_mul_D<<<block_num, thread_num>>>(res[i].gv, res[i-1].gv, d_values[i].gv, d_row_offsets[i], d_column_indices[i], total_num, R[i]+L[i], L[i], start, offset_out, offset_in);
                // gpu_cal_mat_mul_D_exchange<<<block_num, thread_num>>>(res[i].gv, res[i-1].gv, d_values[i].gv, d_row_offsets[i], d_column_indices[i], start, R[i], total_num);
            }
        }
    }

    // return res[2*count-1];
}





/*  -----------------------------------------------------------      */


template<typename FieldT>
__global__ void gpu_cal_mat_mul_trans(
    libstl::vector<FieldT> *data_after, libstl::vector<FieldT> *data_out, libstl::vector<FieldT> *data_in, libstl::vector<FieldT> *d_values, 
    int *d_row_offsets, int *d_column_indices, size_t effect_num, size_t one_batch, size_t num, size_t offset_after, size_t offset_out, size_t offset_in,
    libstl::vector<FieldT> *data_trans, size_t offset_trans
){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < effect_num){
        size_t batch_idx = idx / one_batch;
        size_t inner_idx = idx % one_batch;
        if(inner_idx < num){
            FieldT tmp = (*data_in)[batch_idx * offset_in + inner_idx];
            (*data_after)[batch_idx * offset_after + inner_idx] = tmp;
            (*data_trans)[batch_idx + inner_idx * offset_trans] = tmp;
        }else{
            FieldT res = FieldT::zero();
            for(int i=0;i<d_row_offsets[inner_idx-num+1]-d_row_offsets[inner_idx-num];i++){
                int place = d_row_offsets[inner_idx-num] + i;
                res = res + (*data_in)[batch_idx * offset_in + d_column_indices[place]] * (*d_values)[place];
            }
            (*data_out)[batch_idx * offset_out + inner_idx-num] = res;
        }
    }

}

template<typename FieldT>
__global__ void gpu_cal_mat_mul_D_trans(
    libstl::vector<FieldT> *data_out, libstl::vector<FieldT> *data_in, libstl::vector<FieldT> *d_values, 
    int *d_row_offsets, int *d_column_indices, size_t effect_num, size_t one_batch, size_t num, size_t start, size_t offset_out, size_t offset_in,
    libstl::vector<FieldT> *data_trans, size_t offset_trans
){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < effect_num){
        size_t batch_idx = idx / one_batch;
        size_t inner_idx = idx % one_batch;
        if(inner_idx < num){
            FieldT tmp = (*data_in)[inner_idx + batch_idx * offset_in];
            (*data_out)[inner_idx + start + batch_idx * offset_out] = tmp;
            (*data_trans)[(inner_idx + start) * offset_trans + batch_idx] = tmp;
        }else{
            FieldT res = FieldT::zero();
            
            for(int i=0;i<d_row_offsets[inner_idx-num+1]-d_row_offsets[inner_idx-num];i++){
                int place = d_row_offsets[inner_idx-num] + i;
                res = res + (*data_in)[batch_idx * offset_in + d_column_indices[place]] * (*d_values)[place];
            }
            (*data_out)[inner_idx + start + batch_idx * offset_out] = res;
            (*data_trans)[(inner_idx + start) * offset_trans + batch_idx] = res;
        }
    }
}

template<typename FieldT>
__global__ void gpu_cal_mat_mul_D_1(
    libstl::vector<FieldT> *data_out, libstl::vector<FieldT> *data_in, libstl::vector<FieldT> *d_values, 
    int *d_row_offsets, int *d_column_indices, size_t effect_num, size_t one_batch, size_t num, size_t start, size_t offset_out, size_t offset_in
){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < effect_num){
        size_t batch_idx = idx / one_batch;
        size_t inner_idx = idx % one_batch;
        if(inner_idx < num){
            (*data_out)[inner_idx + start + batch_idx * offset_out] = (*data_in)[inner_idx + batch_idx * offset_in];
            // (*data_out)[inner_idx + start + batch_idx * offset_out] = FieldT::from(1);
        }else{
            FieldT res = FieldT::zero();
            
            for(int i=0;i<d_row_offsets[inner_idx-num+1]-d_row_offsets[inner_idx-num];i++){
                int place = d_row_offsets[inner_idx-num] + i;
                res = res + (*data_in)[batch_idx * offset_in + d_column_indices[place]] * (*d_values)[place];
            }
            (*data_out)[inner_idx + start + batch_idx * offset_out] = res;
        }
    }
}

template<typename FieldT> 
void linear_encode<FieldT>::encode(libstl::vector<FieldT> data, size_t batch_size, libstl::vector<FieldT> output, libstl::vector<FieldT> output_trans){
    size_t total_num = 0;
    size_t block_num = 0;
    size_t thread_num = 0;

    for(int i=0;i<2*count;i++){
        if(i < count){
            total_num = (R[i] + L[i])*batch_size;
            thread_num = 32;
            block_num = total_num / thread_num;
            if(total_num % thread_num != 0){
                block_num += 1;
            }
            if(i == 0){
                size_t offset_after = L[i] * 2;
                size_t offset_out = R[i]; 
                size_t offset_in = L[i];
                size_t offset_trans = L[i];
                gpu_cal_mat_mul_trans<<<block_num, thread_num>>>(output.gv, res[i].gv, data.gv, d_values[i].gv, d_row_offsets[i], d_column_indices[i], total_num, R[i] + L[i], L[i], offset_after, offset_out, offset_in, output_trans.gv, offset_trans);
            }else{
                size_t offset_after = L[i] + L[2*count-1-i] + R[2*count-1-i];
                size_t offset_out = R[i]; 
                size_t offset_in = L[i];
                gpu_cal_mat_mul<<<block_num, thread_num>>>(res[2*count-1-i].gv, res[i].gv, res[i-1].gv, d_values[i].gv, d_row_offsets[i], d_column_indices[i], total_num, R[i] + L[i], L[i], offset_after, offset_out, offset_in);
            }
        }else{
            total_num = (R[i]+L[i])*batch_size;
            thread_num = 32;
            block_num = total_num / thread_num;
            if(total_num % thread_num != 0){
                block_num += 1;
            }
            if(i == 2*count-1){
                size_t start = L[2*count-1-i];
                size_t offset_out = 2 * L[2*count-1-i]; 
                size_t offset_in = L[2*count-i] + L[i-1] + R[i-1];
                size_t offset_trans = L[2*count-1-i];
                gpu_cal_mat_mul_D_trans<<<block_num, thread_num>>>(output.gv, res[i-1].gv, d_values[i].gv, d_row_offsets[i], d_column_indices[i], total_num, R[i]+L[i], L[i], start, offset_out, offset_in, output_trans.gv, offset_trans);
            }else{
                size_t start = L[2*count-1-i];
                size_t offset_out = L[2*count-1-i] + L[i] + R[i]; 
                size_t offset_in = L[2*count-i] + L[i-1] + R[i-1];
                if(i == count){
                    offset_in = R[i-1];
                }else{
                    // gpu_cal_mat_mul_D_1<<<block_num, thread_num>>>(res[i].gv, res[i-1].gv, d_values[i].gv, d_row_offsets[i], d_column_indices[i], total_num, R[i]+L[i], L[i], start, offset_out, offset_in);
                }
                gpu_cal_mat_mul_D<<<block_num, thread_num>>>(res[i].gv, res[i-1].gv, d_values[i].gv, d_row_offsets[i], d_column_indices[i], total_num, R[i]+L[i], L[i], start, offset_out, offset_in);

                
            }
        }
    }

}



/*  -----------------------------------------------------------      */
// template<typename FieldT>
// __global__ void gpu_mat_trans(libstl::vector<FieldT> *src, libstl::vector<FieldT> *dst, size_t row, size_t col){
//     // size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
//     const int TILE_WIDTH = 32;
//     const int TILE_HEIGHT = 16;
//     __shared__ FieldT tile[TILE_HEIGHT][TILE_WIDTH + 1];
    
//     int in_x = blockIdx.x * TILE_HEIGHT + threadIdx.x;
//     int in_y = blockIdx.y * TILE_WIDTH + threadIdx.y;
    
//     // 检查边界并读取到共享内存
//     if (in_x < row && in_y < col) {
//         tile[threadIdx.x][threadIdx.y] = (*src)[in_x * col + in_y];
//     }
    
//     __syncthreads();
    
//     // 计算转置后的输出坐标
//     int out_x = blockIdx.y * TILE_WIDTH + threadIdx.y;
//     int out_y = blockIdx.x * TILE_HEIGHT + threadIdx.x;
    
//     // 写入输出
//     if (out_x < col && out_y < row) {
//         (*dst)[out_x * row + out_y] = tile[threadIdx.x][threadIdx.y];
//     }
// }

template<typename FieldT>
__global__ void gpu_mat_trans(libstl::vector<FieldT> *src, libstl::vector<FieldT> *dst, size_t row, size_t col){
    // size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int TILE_DIM = 16;
    __shared__ FieldT tile[TILE_DIM][TILE_DIM + 1];
    int x = blockIdx.x * TILE_DIM + threadIdx.x;
    int y = blockIdx.y * TILE_DIM + threadIdx.y;
    tile[threadIdx.y][threadIdx.x] = (*src)[y * col + x];
    __syncthreads();

    x = blockIdx.y * TILE_DIM + threadIdx.x;
    y = blockIdx.x * TILE_DIM + threadIdx.y;
    (*dst)[y * row + x] = tile[threadIdx.x][threadIdx.y];
}



template<typename FieldT> 
void linear_encode<FieldT>::trans(libstl::vector<FieldT> src, libstl::vector<FieldT> dst, size_t row, size_t col){
    // src (row, col)
    // dst (col, row)
    dim3 blockSize(16, 16);  // x,y
    dim3 gridSize((col + blockSize.x - 1) / blockSize.x, (row + blockSize.y - 1) / blockSize.y);
    gpu_mat_trans<<<gridSize, blockSize>>>(src.gv, dst.gv, row, col);
}


