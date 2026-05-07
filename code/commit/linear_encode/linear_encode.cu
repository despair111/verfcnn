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
linear_encode<FieldT>::linear_encode(size_t n, size_t n0, double alpha, double r, size_t cn, size_t dn){
    this->n = n;
    this->n0 = n0;
    this->alpha = alpha;
    this->r = r;
    this->cn = cn;
    this->dn = dn;

    size_t num = n;
    while(num > n0){
        num = (size_t)(num * alpha);
        count += 1;
    }

    L = (size_t *)malloc(2*count*sizeof(size_t));
    R = (size_t *)malloc(2*count*sizeof(size_t));

    res = (libstl::vector<FieldT> *)malloc(2*count*sizeof(libstl::vector<FieldT>));

    num = n;
    for(int i=0;i<count;i++){
        L[i] = num;
        R[i] = (size_t)(num * alpha);

        new (&(res[i])) libstl::vector<FieldT>(R[i]);

        if(i == count-1){
            L[2*count-1-i] = R[i];
        }else{
            L[2*count-1-i] = (size_t)(r * R[i]);
        }

        R[2*count-1-i] = (size_t)(num * (r - 1) - L[2*count-1-i]);

        new (&(res[2*count-1-i])) libstl::vector<FieldT>(r * num);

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
__global__ void gpu_cal_mat_mul(libstl::vector<FieldT> *data_after, libstl::vector<FieldT> *data_out, libstl::vector<FieldT> *data_in, libstl::vector<FieldT> *d_values, int *d_row_offsets, int *d_column_indices, size_t num, size_t total_num){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < total_num){
        if(idx < num){
            (*data_after)[idx] = (*data_in)[idx];
        }else{
            FieldT res = FieldT::zero();
        
            for(int i=0;i<d_row_offsets[idx-num+1]-d_row_offsets[idx-num];i++){
                int place = d_row_offsets[idx-num] + i;
                res = res + (*data_in)[d_column_indices[place]] * (*d_values)[place];
            }
            // printf("%lu\n", res);
            (*data_out)[idx-num] = res;
        }
    }

}

template<typename FieldT>
__global__ void gpu_cal_mat_mul_D(libstl::vector<FieldT> *data_out, libstl::vector<FieldT> *data_in, libstl::vector<FieldT> *d_values, int *d_row_offsets, int *d_column_indices, size_t start, size_t num, size_t total_num){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < total_num){
        if(idx < num){
            (*data_out)[idx + start] = (*data_in)[idx];
        }else{
            FieldT res = FieldT::zero();
            
            for(int i=0;i<d_row_offsets[idx-num+1]-d_row_offsets[idx-num];i++){
                int place = d_row_offsets[idx-num] + i;
                res = res + (*data_in)[d_column_indices[place]] * (*d_values)[place];
            }
            // printf("%lu\n", res);
            (*data_out)[idx + start] = res;
        }
    }
}


template<typename FieldT>
__global__ void gpu_cal_mat_mul_exchange(libstl::vector<FieldT> *data_after, libstl::vector<FieldT> *data_out, libstl::vector<FieldT> *data_in, libstl::vector<FieldT> *d_values, int *d_row_offsets, int *d_column_indices, size_t num, size_t total_num){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < total_num){
        if(idx < num){
            FieldT res = FieldT::zero();
        
            for(int i=0;i<d_row_offsets[idx+1]-d_row_offsets[idx];i++){
                int place = d_row_offsets[idx] + i;
                res = res + (*data_in)[d_column_indices[place]] * (*d_values)[place];
            }
            (*data_out)[idx] = res;
        }else{
            (*data_after)[idx-num] = (*data_in)[idx-num];
        }
    }

}

template<typename FieldT>
__global__ void gpu_cal_mat_mul_D_exchange(libstl::vector<FieldT> *data_out, libstl::vector<FieldT> *data_in, libstl::vector<FieldT> *d_values, int *d_row_offsets, int *d_column_indices, size_t start, size_t num, size_t total_num){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < total_num){
        if(idx < num){
            FieldT res = FieldT::zero();
            
            for(int i=0;i<d_row_offsets[idx+1]-d_row_offsets[idx];i++){
                int place = d_row_offsets[idx] + i;
                res = res + (*data_in)[d_column_indices[place]] * (*d_values)[place];
            }
            // printf("%lu\n", res);
            (*data_out)[total_num - num + start + idx] = res;
        }else{
            (*data_out)[start + idx - num] = (*data_in)[idx - num];
        }
    }
}


template<typename FieldT> 
libstl::vector<FieldT> linear_encode<FieldT>::encode(libstl::vector<FieldT> data){
    size_t total_num = 0;
    size_t block_num = 0;
    size_t thread_num = 0;
    if(count == 0){
        return data;
    }
    for(int i=0;i<2*count;i++){
        if(i < count){
            total_num = R[i] + L[i];
            thread_num = 32;
            block_num = total_num / thread_num;
            if(total_num % thread_num != 0){
                block_num += 1;
            }
            if(i == 0){
                // gpu_cal_mat_mul<<<block_num, thread_num>>>(res[2*count-1-i].gv, res[i].gv, data.gv, d_values[i].gv, d_row_offsets[i], d_column_indices[i], L[i], total_num);
                gpu_cal_mat_mul_exchange<<<block_num, thread_num>>>(res[2*count-1-i].gv, res[i].gv, data.gv, d_values[i].gv, d_row_offsets[i], d_column_indices[i], R[i], total_num);
                // size_t bytes = 0;
                // void* storage = libstl::alg_spmv(res[i], data, d_values[i], d_row_offsets[i], d_column_indices[i], (int)R[i], (int)L[i], (int)nonzero[i], bytes);
                // libstl::alg_spmv(res[i], data, d_values[i], d_row_offsets[i], d_column_indices[i], (int)R[i], (int)L[i], (int)nonzero[i], storage, bytes);
            }else{
                // gpu_cal_mat_mul<<<block_num, thread_num>>>(res[2*count-1-i].gv, res[i].gv, res[i-1].gv, d_values[i].gv, d_row_offsets[i], d_column_indices[i], L[i], total_num);
                gpu_cal_mat_mul_exchange<<<block_num, thread_num>>>(res[2*count-1-i].gv, res[i].gv, res[i-1].gv, d_values[i].gv, d_row_offsets[i], d_column_indices[i], R[i], total_num);
                // size_t bytes = 0;
                // void* storage = libstl::alg_spmv(res[i], res[i-1], d_values[i], d_row_offsets[i], d_column_indices[i], (int)R[i], (int)L[i], (int)nonzero[i], bytes);
                // libstl::alg_spmv(res[i], res[i-1], d_values[i], d_row_offsets[i], d_column_indices[i], (int)R[i], (int)L[i], (int)nonzero[i], storage, bytes);
            }
        }else{
            total_num = R[i]+L[i];
            thread_num = 32;
            block_num = total_num / thread_num;
            if(total_num % thread_num != 0){
                block_num += 1;
            }
            // size_t num = L[i];
            size_t start = L[2*count-1-i];
            // gpu_cal_mat_mul_D<<<block_num, thread_num>>>(res[i].gv, res[i-1].gv, d_values[i].gv, d_row_offsets[i], d_column_indices[i], start, L[i], total_num);
            gpu_cal_mat_mul_D_exchange<<<block_num, thread_num>>>(res[i].gv, res[i-1].gv, d_values[i].gv, d_row_offsets[i], d_column_indices[i], start, R[i], total_num);
        }
    }

    return res[2*count-1];
}





/*  -----------------------------------------------------------      */

