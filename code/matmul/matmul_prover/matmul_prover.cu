#include "matmul_prover.cuh"



/*  -----------------------------------------------------------      */

template<typename FieldT> 
matmul_prover<FieldT>::matmul_prover(size_t logm, size_t logk, size_t logn){
    this->logm = logm;
    this->logn = logn;
    this->logk = logk;

    m = 1 << logm;
    n = 1 << logn;
    k = 1 << logk;

    new (&A) libstl::vector<FieldT>(m*k);
    new (&C) libstl::vector<FieldT>(m*n);

    B = (libstl::vector<FieldT> *)malloc(sizeof(libstl::vector<FieldT>) * 2);
    for(int i=0;i<2;i++){
        new (&(B[i])) libstl::vector<FieldT>(k*n);
    }

    B_flag = 0;

}




/*  -----------------------------------------------------------      */


template<typename FieldT> 
__global__ void gpu_read_data(libstl::vector<FieldT>* dst, libstl::vector<FieldT>* src){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    (*dst)[tid] = (*src)[tid];
}


template<typename FieldT> 
void matmul_prover<FieldT>::read_data(libstl::vector<FieldT> A_src, libstl::vector<FieldT> B_src, libstl::vector<FieldT> C_src){
    size_t total_num = m*k;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    gpu_read_data<<<block_num, thread_num>>>(A.gv, A_src.gv);

    total_num = k*n;
    thread_num = 32;
    block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    gpu_read_data<<<block_num, thread_num>>>(B[B_flag].gv, B_src.gv);

    // test1_1<<<1,1>>>(B[B_flag].gv);

    total_num = m*n;
    thread_num = 32;
    block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    gpu_read_data<<<block_num, thread_num>>>(C.gv, C_src.gv);

}



/*  -----------------------------------------------------------      */


template<typename FieldT> 
__global__ void gpu_update_AC(libstl::vector<FieldT> *data, FieldT *rv, size_t r_offset, size_t total_num){
    FieldT r = rv[r_offset];
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    FieldT t0 = (*data)[idx];
    FieldT t1 = (*data)[idx + total_num];
    FieldT res = (t1-t0) * r + t0;
    (*data)[idx] = res;
    // if(idx == 0){
    //     printf("%lu\n", r);
    // }
}


template<typename FieldT> 
__global__ void gpu_update_B(libstl::vector<FieldT> *src, libstl::vector<FieldT> *dst, FieldT *rv, size_t r_offset, size_t inner){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t k_idx = idx / inner;
    size_t inner_idx = idx % inner;
    FieldT r = rv[r_offset];
    FieldT t0 = (*src)[k_idx * inner * 2 + inner_idx];
    FieldT t1 = (*src)[k_idx * inner * 2 + inner_idx + inner];
    FieldT res = (t1-t0) * r + t0;
    (*dst)[idx] = res;
    // if(idx == 0){
    //     printf("%lu\n", r);
    // }
}


template<typename FieldT> 
void matmul_prover<FieldT>::get_rmrn(FieldT *rm, FieldT*rn){
    // test0<<<1,1>>>(rm);
    size_t total_num = 0;
    size_t thread_num = 0;
    size_t block_num = 0;

    // 计算C
    for(int i=0;i<logm + logn;i++){
        total_num = 1 << (logm + logn - i - 1);
        thread_num = 32;
        block_num = total_num / thread_num;
        if(block_num == 0){
            block_num = 1;
            thread_num = total_num;
        }
        if(i < logm){
            gpu_update_AC<<<block_num, thread_num>>>(C.gv, rm, i, total_num);
        }else{
            gpu_update_AC<<<block_num, thread_num>>>(C.gv, rn, i-logm, total_num);
        }
        // printf("%d\n", (int)total_num);
    }

    // test1<<<1,1>>>(C.gv);


    // 计算A
    for(int i=0;i<logm;i++){
        total_num = 1 << (logm + logk - i - 1);
        thread_num = 32;
        block_num = total_num / thread_num;
        if(block_num == 0){
            block_num = 1;
            thread_num = total_num;
        }
        gpu_update_AC<<<block_num, thread_num>>>(A.gv, rm, i, total_num);
        // printf("%d\n", (int)total_num);
    }
    // test1_1<<<1,1>>>(A.gv);

    // 计算B
    for(int i=0;i<logn;i++){
        total_num = 1 << (logn + logk - i - 1);
        thread_num = 32;
        block_num = total_num / thread_num;
        if(block_num == 0){
            block_num = 1;
            thread_num = total_num;
        }
        gpu_update_B<<<block_num, thread_num>>>(B[B_flag].gv, B[1-B_flag].gv, rn, i, 1 << (logn - i - 1));
        B_flag = 1 - B_flag;
        // printf("%d\n", (int)(1 << (logn - i - 1)));
    }
    // test1_1<<<1,1>>>(B[B_flag].gv);
    // test1<<<1,1>>>(C.gv);
}




/*  -----------------------------------------------------------      */


template<typename FieldT> 
void matmul_prover<FieldT>::free(){
    A.free();
    C.free();
    for(int i=0;i<2;i++){
        B[i].free();
    }
}


/*  -----------------------------------------------------------      */

