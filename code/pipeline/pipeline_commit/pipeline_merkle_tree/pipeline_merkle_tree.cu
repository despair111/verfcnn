#include "pipeline_merkle_tree.cuh"


/*  -----------------------------------------------------------      */

template<typename FieldT> 
pipeline_merkle_tree<FieldT>::pipeline_merkle_tree(size_t logn, size_t max_bsz){
    this->logn = logn;
    this->n = 1 << logn;
    this->max_bsz = max_bsz;

    data = (libstl::vector<FieldT> *)malloc(sizeof(libstl::vector<FieldT>) * 2);
    for(int i=0;i<2;i++){
        new (&(data[i])) libstl::vector<FieldT>(n * max_bsz);
    }

    flag = 0;
    // gap = 1 << 7;

}


/*  -----------------------------------------------------------      */

// template<typename FieldT> 
// __global__ void gpu_cal_pipeline_tree(
//     libstl::vector<FieldT> *src_out, libstl::vector<FieldT> *dst_out,
//     libstl::vector<FieldT> *src_inner, libstl::vector<FieldT> *dst_inner,
//     size_t total_num, size_t n, size_t gap, size_t batch_size
// ){
//     size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
//     size_t tid = threadIdx.x;
//     size_t bid = blockIdx.x;

//     if(idx < total_num){
//         size_t level = 0;  // 第几个
//         size_t tmp_n = n * batch_size;
//         size_t tmp_idx = idx;   // 内部idx
//         while(tmp_idx >= tmp_n && tmp_n > batch_size){
//             level += 1;
//             tmp_idx %= tmp_n;
//             tmp_n /= gap;
//         }

//         size_t BLOCK_SIZE = 128;
//         __shared__ FieldT smem[256];

//         // if(idx == 0){
//         //     printf("%d\n", int(n * batch_size));
//         // }
//         // if(idx < n * batch_size){   
//         if(level == 0){    
//             if(BLOCK_SIZE * batch_size <= tmp_n){
//                 smem[BLOCK_SIZE + tid] = (*src_out)[tmp_idx];
//                 __syncthreads();

//                 FieldT tmp = FieldT::zero();
//                 size_t offset = BLOCK_SIZE;
//                 for(int i=BLOCK_SIZE >> 1;i>0;i>>=1){
//                     if(tid < i){
//                         hash_sha256_digest(&(smem[offset + tid*2]), &(smem[offset+tid*2+1]), &tmp);
//                         offset >>= 1;
//                         smem[offset + tid] = tmp;
//                     }
//                     __syncthreads();
//                 }   
//                 __syncthreads();
//                 if(tid == 0){
//                     if(BLOCK_SIZE * batch_size == tmp_n){
//                         size_t bsz_idx = tmp_idx / tmp_n;
//                         (*dst_out)[bsz_idx] = tmp;
//                     }else{
//                         size_t dst_offset = (tmp_n + tmp_idx) / gap;
//                         (*dst_inner)[dst_offset] = tmp;
//                     }
//                 }

//             }else{
//                 size_t parallel_num = BLOCK_SIZE / n;
//                 BLOCK_SIZE = n;
//                 size_t bsz_idx = tid / BLOCK_SIZE;
//                 size_t bsz_inner_idx = tid % BLOCK_SIZE;
//                 size_t smem_idx = bsz_idx * BLOCK_SIZE * 2 + BLOCK_SIZE + bsz_inner_idx;
//                 smem[smem_idx] = (*src_out)[tmp_idx];
//                 __syncthreads();

//                 FieldT tmp = FieldT::zero();
//                 size_t offset = BLOCK_SIZE;
//                 for(int i=BLOCK_SIZE >> 1;i>0;i>>=1){
//                     if(bsz_inner_idx < i){
//                         hash_sha256_digest(&(smem[bsz_idx * BLOCK_SIZE * 2 + offset + bsz_inner_idx*2]), &(smem[bsz_idx * BLOCK_SIZE * 2 + offset + bsz_inner_idx*2+1]), &tmp);
//                         offset >>= 1;
//                         smem[bsz_idx * BLOCK_SIZE * 2 + offset + bsz_inner_idx] = tmp;
//                     }
//                     __syncthreads();
//                 }
//                 __syncthreads();
//                 if(bsz_inner_idx == 0){
//                     (*dst_out)[bsz_idx] = tmp;
//                 }
//             }

//         }else{   // 此时数据来源是 src_inner
//             size_t src_inner_offset = tmp_n;
//             if(BLOCK_SIZE * batch_size <= tmp_n){
//                 smem[BLOCK_SIZE + tid] = (*src_inner)[tmp_idx + src_inner_offset];
//                 __syncthreads();

//                 FieldT tmp = FieldT::zero();
//                 size_t offset = BLOCK_SIZE;
//                 for(int i=BLOCK_SIZE >> 1;i>0;i>>=1){
//                     if(tid < i){
//                         hash_sha256_digest(&(smem[offset + tid*2]), &(smem[offset+tid*2+1]), &tmp);
//                         offset >>= 1;
//                         smem[offset + tid] = tmp;
//                     }
//                     __syncthreads();
//                 }   

//                 __syncthreads();
//                 if(tid == 0){
//                     if(BLOCK_SIZE * batch_size == tmp_n){
//                         size_t bsz_idx = tmp_idx / tmp_n;
//                         (*dst_out)[bsz_idx] = tmp;
//                     }else{
//                         size_t dst_offset = (tmp_n + tmp_idx) / gap;
//                         (*dst_inner)[dst_offset] = tmp;
//                     }
//                 }

//             }else{
//                 size_t parallel_num = BLOCK_SIZE / (tmp_n / batch_size);
//                 BLOCK_SIZE = tmp_n / batch_size;
//                 size_t bsz_idx = tid / BLOCK_SIZE;
//                 size_t bsz_inner_idx = tid % BLOCK_SIZE;
//                 size_t smem_idx = bsz_idx * BLOCK_SIZE * 2 + BLOCK_SIZE + bsz_inner_idx;
//                 smem[smem_idx] = (*src_inner)[tmp_idx + src_inner_offset];
                
//                 __syncthreads();

//                 FieldT tmp = FieldT::zero();
//                 size_t offset = BLOCK_SIZE;
//                 for(int i=BLOCK_SIZE >> 1;i>0;i>>=1){
//                     if(bsz_inner_idx < i){
//                         hash_sha256_digest(&(smem[bsz_idx * BLOCK_SIZE * 2 + offset + bsz_inner_idx*2]), &(smem[bsz_idx * BLOCK_SIZE * 2 + offset + bsz_inner_idx*2+1]), &tmp);
//                         offset >>= 1;
//                         smem[bsz_idx * BLOCK_SIZE * 2 + offset + bsz_inner_idx] = tmp;
//                     }
//                     __syncthreads();
//                 }
//                 __syncthreads();
//                 if(bsz_inner_idx == 0){
//                     (*dst_out)[tmp_idx/BLOCK_SIZE] = tmp;
//                 }
//             }
//         }


//     }
    
// }



// template<typename FieldT> 
// void pipeline_merkle_tree<FieldT>::cal_tree(libstl::vector<FieldT> src, libstl::vector<FieldT> res, size_t num){
//     size_t batch_size = num;
//     size_t total_num = n;
//     size_t gap = 128;

//     size_t tmp = n / gap;
//     while(tmp > 1){
//         total_num += tmp;
//         tmp /= gap; 
//     }

//     // printf("%d\n", (int)total_num);
//     total_num = batch_size * total_num;

//     size_t thread_num = 128;
//     size_t block_num = total_num / thread_num;
//     if(total_num % thread_num != 0){
//         block_num += 1;
//     }
//     // printf("%d\n", (int)total_num);
//     // printf("%d\n", (int)thread_num);
//     // printf("%d\n", (int)block_num);

//     gpu_cal_pipeline_tree<<<block_num, thread_num>>>(src.gv, res.gv, data[flag].gv, data[1-flag].gv, total_num, n, gap, batch_size);
//     flag = 1 - flag;

// }


/*  -----------------------------------------------------------      */

template<typename FieldT> 
__global__ void gpu_cal_pipeline_tree(
    libstl::vector<FieldT> *src_out, libstl::vector<FieldT> *dst_out,
    libstl::vector<FieldT> *src_inner, libstl::vector<FieldT> *dst_inner,
    size_t total_num, size_t logn, size_t n, size_t batch_size
){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;

    if(idx < total_num){
        size_t level = 0;  
        size_t tmp_n = n * batch_size;
        tmp_n >>= 1;
        size_t tmp_idx = idx;   
        while(tmp_idx >= tmp_n){
            level += 1;
            tmp_idx %= tmp_n;
            tmp_n >>= 1;
        }
        if(level == 0){
            size_t src_dix = tmp_idx * 2;
            size_t dst_idx = tmp_n + tmp_idx;
            FieldT tmp = FieldT::zero();
            FieldT t0 = (*src_out)[src_dix];
            FieldT t1 = (*src_out)[src_dix + 1];
            hash_sha256_digest(&t0, &t1, &tmp);
            (*dst_inner)[dst_idx] = tmp;
        }else if(level < logn){
            size_t dst_idx = tmp_n + tmp_idx;
            size_t src_dix = dst_idx * 2;
            FieldT tmp = FieldT::zero();
            FieldT t0 = (*src_inner)[src_dix];
            FieldT t1 = (*src_inner)[src_dix + 1];
            hash_sha256_digest(&t0, &t1, &tmp);
            // hash_sha256_digest(&((*src_inner)[src_dix]), &((*src_inner)[src_dix + 1]), &tmp);
            if(level == logn-1){
                dst_idx = tmp_idx;
                (*dst_out)[dst_idx] = tmp;
            }else{
                (*dst_inner)[dst_idx] = tmp;
            }  
        }
    }
}


template<typename FieldT> 
void pipeline_merkle_tree<FieldT>::cal_tree(libstl::vector<FieldT> src, libstl::vector<FieldT> res, size_t num){
    size_t batch_size = num;
    size_t total_num = n-1;
    total_num = batch_size * total_num;

    size_t thread_num = 128;
    size_t block_num = total_num / thread_num;
    if(total_num % thread_num != 0){
        block_num += 1;
    }

    gpu_cal_pipeline_tree<<<block_num, thread_num>>>(src.gv, res.gv, data[flag].gv, data[1-flag].gv, total_num, logn, n, batch_size);
    flag = 1 - flag;

}


/*  -----------------------------------------------------------      */



/*  -----------------------------------------------------------   */


template<typename FieldT> 
void pipeline_merkle_tree<FieldT>::free(){
    for(int i=0;i<2;i++){
        data[i].free();
    }
}



