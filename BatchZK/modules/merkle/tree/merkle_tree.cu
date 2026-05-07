#include "merkle_tree.cuh"

template<typename FieldT> 
__global__ void init_vector(libstl::vector<FieldT> *data){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    (*data)[tid] = FieldT(0);
}

/* 哈希函数 */
// template<typename FieldT>
// __device__ void hash_function(FieldT *data1, FieldT *data2, FieldT *res){
//     FieldT temp = data1[0] + data2[0];
//     res[0] = temp;
// }

/* 构造函数 */
template<typename FieldT> 
__global__ void change_vector_pointer(libstl::vector<FieldT> *gpu_data, libstl::vector<FieldT> *data, size_t i){
    gpu_data[i].gv = data;
}

__global__ void change_size_t_pointer(size_t **gpu_data, size_t *data, size_t i){
    gpu_data[i] = data;
}

template<typename FieldT> 
merkle_tree<FieldT>::merkle_tree(size_t n){
    this->n = n;
    this->current = 0;

    size_t i = 0;
    size_t total_num = 1 << n;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;

    new (&data1) libstl::vector<FieldT>(total_num);
    init_vector<<<block_num, thread_num>>>(data1.gv);
    new (&data2) libstl::vector<FieldT>(total_num);
    init_vector<<<block_num, thread_num>>>(data2.gv);

    total_num = 1 << (n+1);
    thread_num = 32;
    block_num = total_num / thread_num;
    new (&check_data_total) libstl::vector<FieldT>(total_num);
    init_vector<<<block_num, thread_num>>>(check_data_total.gv);

}


/* 读取数据 */

template<typename FieldT> 
__global__ void gpu_merkle_read_data(libstl::vector<FieldT> *dst, libstl::vector<FieldT> *source, size_t n){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t gap = 1 << n;
    (*dst)[tid+gap] = (*source)[tid];
}

template<typename FieldT> 
void merkle_tree<FieldT>::read_data(libstl::vector<FieldT> new_data){
    this->new_data = new_data;
    if(current==0){
        data = data1;
        next_data = data2;
    }else{
        data = data2;
        next_data = data1;
    }
    current = 1 - current;

}

/* 构建merkle树 */
template<typename FieldT> 
__global__ void gpu_create_tree(libstl::vector<FieldT> *data, libstl::vector<FieldT> *next_data, libstl::vector<FieldT> *new_data, size_t n){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t level = 0;
    size_t id = tid;
    if(id!=0){
        while(id/2 != 0){
            level++;
            id/=2;
        }
        if(level==n-1){
            size_t inner = tid - (1 << level);
            FieldT temp1 = (*new_data)[inner * 2];
            FieldT temp2 = (*new_data)[inner * 2 + 1];
            FieldT res = FieldT(0);
            hash_sha256_digest(&temp1, &temp2, &res);
            (*next_data)[tid] = res;
        }else{
            FieldT temp1 = (*data)[tid * 2];
            FieldT temp2 = (*data)[tid * 2 + 1];
            FieldT res = FieldT(0);
            hash_sha256_digest(&temp1, &temp2, &res);
            (*next_data)[tid] = res;
        }
    }
}


template<typename FieldT> 
__global__ void gpu_read_check_data_total(libstl::vector<FieldT> *check_data_total, libstl::vector<FieldT> *next_data, libstl::vector<FieldT> *new_data, size_t n){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t num = 1 << n;
    (*check_data_total)[tid] = (*next_data)[tid];
    (*check_data_total)[tid + num] = (*new_data)[tid];
}


template<typename FieldT> 
void merkle_tree<FieldT>::create_tree(){
    size_t total_num = 1 << n;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    gpu_create_tree<<<block_num, thread_num>>>(data.gv, next_data.gv, new_data.gv, n);

    // 应该从cpu中读取数据到check_data_total

    // gpu_read_check_data_total<<<block_num, thread_num>>>(check_data_total.gv, next_data.gv, new_data.gv, n);
}


/* 进行merkle树的check */

template<typename FieldT> 
__global__ void gpu_create_check_data(libstl::vector<FieldT> *check_data, size_t* check_order, libstl::vector<FieldT> *data, size_t idx, size_t n){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t i = 0;
    size_t len = 1 << n;
    size_t id = idx + len;
    (*check_data)[0] = (*data)[id];
    for(i=1;i<n+1;i++){
        if(id%2==0){
            check_order[i-1] = 0;
            id += 1;
        }else{
            check_order[i-1] = 1;
            id -= 1;
        }
        (*check_data)[i] = (*data)[id];
        id /= 2;
    }
    (*check_data)[n+1] = (*data)[1];
}


template<typename FieldT> 
__global__ void gpu_check_tree(libstl::vector<FieldT> *data, size_t **order, size_t n){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t i = 0;
    FieldT temp1 = (*(data[tid].gv))[0];
    FieldT temp2 = FieldT(0);
    FieldT res = FieldT(0);
    for(i=1;i<n+1;i++){
        temp2 = (*(data[tid].gv))[i];
        if(order[tid][i-1] == 0){
            hash_sha256_digest(&temp1, &temp2, &res);
        }else{
            hash_sha256_digest(&temp2, &temp1, &res);
        }
        temp1 = res;
    }
    if(temp1 != (*(data[tid].gv))[n+1]){
        printf("tree check failed\n");
        // printf("%lu",temp1.as_ulong());
        // printf("%lu",(*(data[tid].gv))[n+1].as_ulong());
    }else{
        //printf("tree check success\n");
    }
}


template<typename FieldT> 
void merkle_tree<FieldT>::check_tree(size_t check_num, size_t *idx){
    libstl::vector<FieldT> *check_data;
    libstl::vector<FieldT> *gpu_check_data;
    check_data = new libstl::vector<FieldT>[check_num];
    cudaMalloc((void**)&gpu_check_data, check_num * sizeof(libstl::vector<FieldT>));
    check_order = (size_t **)malloc(check_num * sizeof(size_t *));
    cudaMalloc((void**)&gpu_check_order, check_num * sizeof(size_t *));
    size_t i = 0;
    size_t total_num = n+2;
    size_t block_num = 1;
    size_t thread_num = n+2;
    // test1<<<1,1>>>(data[0].gv);
    for(i=0;i<check_num;i++){
        new (&check_data[i]) libstl::vector<FieldT>(total_num);
        cudaMalloc((void**)&check_order[i], n * sizeof(size_t));
        gpu_create_check_data<<<block_num, thread_num>>>(check_data[i].gv, check_order[i], check_data_total.gv, idx[i], n);
        change_vector_pointer<<<1,1>>>(gpu_check_data, check_data[i].gv, i);
        change_size_t_pointer<<<1,1>>>(gpu_check_order, check_order[i], i);
    }

    block_num = 1;
    thread_num = check_num;
    gpu_check_tree<<<block_num, thread_num>>>(gpu_check_data, gpu_check_order, n);

}


