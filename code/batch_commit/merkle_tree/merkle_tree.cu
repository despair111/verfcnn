#include "merkle_tree.cuh"


/*  -----------------------------------------------------------      */

template<typename FieldT> 
merkle_tree<FieldT>::merkle_tree(size_t logn, size_t max_bsz){
    this->logn = logn;
    this->n = 1 << logn;
    this->max_bsz = max_bsz;
    this->flag = 0;

    data = (libstl::vector<FieldT> *)malloc(sizeof(libstl::vector<FieldT>) * 2);
    for(int i=0;i<2;i++){
        new (&(data[i])) libstl::vector<FieldT>(n * max_bsz);
    }

    // new (&(res)) libstl::vector<FieldT>(max_bsz);
    // cudaMalloc((void**)&res, 1 * sizeof(FieldT));

}



/*  -----------------------------------------------------------      */

template<typename FieldT> 
__global__ void gpu_cal_tree(libstl::vector<FieldT> *src, libstl::vector<FieldT> *dst, libstl::vector<FieldT> *res, size_t batch_size){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t tid = threadIdx.x;
    size_t bid = blockIdx.x;
    size_t BLOCK_SIZE = blockDim.x;

    __shared__ FieldT smem[256];
    smem[tid + BLOCK_SIZE] = (*src)[idx];
    __syncthreads();

    FieldT tmp = FieldT::zero();
    size_t offset = BLOCK_SIZE;
    for(int i=BLOCK_SIZE >> 1;i>0;i>>=1){
        if(tid < i){
            hash_sha256_digest(&(smem[offset + tid*2]), &(smem[offset+tid*2+1]), &tmp);
            offset >>= 1;
            smem[offset + tid] = tmp;
        }
        __syncthreads();
    }

    if(tid == 0){
        (*dst)[bid] = tmp;
        if(gridDim.x == batch_size){
            (*res)[bid] = tmp;
        }
    }

    // if(idx == 0){
    //     hash_sha256_digest(&(FieldT::from(100)), &(FieldT::from(100)), &tmp);
    //     printf("%lu\n", tmp);
    // }


}



template<typename FieldT> 
void merkle_tree<FieldT>::cal_tree(libstl::vector<FieldT> src, libstl::vector<FieldT> res, size_t num){
    size_t batch_size = num;

    size_t total_num = 0;
    size_t thread_num = 0;
    size_t block_num = 0;

    int start = 0;
    int tmp_num = n;
    
    while(tmp_num > 1){
        total_num = tmp_num;
        thread_num = 128;
        block_num = total_num / thread_num;
        if(block_num == 0){
            block_num = 1;
            thread_num = total_num;
        }
        block_num *= batch_size;
        // printf("%zu %zu\n", block_num, thread_num);
        if(start == 0){
            gpu_cal_tree<<<block_num, thread_num>>>(src.gv, data[flag].gv, res.gv, batch_size);
            start = 1;
        }else{
            gpu_cal_tree<<<block_num, thread_num>>>(data[flag].gv, data[1-flag].gv, res.gv, batch_size);
            flag = 1 - flag;
        }
        tmp_num /= 128;
    }

    // test1<<<1,1>>>(data[flag].gv);

    // return res;
}

/*  -----------------------------------------------------------      */

template<typename FieldT> 
void merkle_tree<FieldT>::free(){
    for(int i=0;i<2;i++){
        data[i].free();
    }
}



/*  -----------------------------------------------------------      */

