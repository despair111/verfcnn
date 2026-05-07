#include "commit_verifier.cuh"

/*  -----------------------------------------------------------      */


template<typename FieldT> 
commit_verifier<FieldT>::commit_verifier(size_t logn){
    this->logn = logn;
    this->n = 1 << logn;
    this->logk = logn / 2;
    this->k = 1 << logk;

    new (&gamma0) libstl::vector<FieldT>(k);

    new (&y) libstl::vector<FieldT>(k);


}



/*  -----------------------------------------------------------      */


template<typename FieldT> 
__global__ void gpu_create_gamma0(libstl::vector<FieldT>* data, size_t num){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    (*data)[idx] = FieldT::from(num);
}


template<typename FieldT> 
libstl::vector<FieldT> commit_verifier<FieldT>::gen_gamma0(){
    size_t total_num = k;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    gpu_create_gamma0<<<block_num, thread_num>>>(gamma0.gv, 2);
    return gamma0;
}


/*  -----------------------------------------------------------      */

template<typename FieldT> 
__global__ void gpu_cal_mul_offset(libstl::vector<FieldT>* C, libstl::vector<FieldT>* A, libstl::vector<FieldT>* B, size_t offset){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    (*C)[idx] = (*A)[idx] * (*B)[offset + idx];
}


template<typename FieldT> 
__global__ void gpu_copy_data_offset(libstl::vector<FieldT>* dst, libstl::vector<FieldT>* src, size_t offset){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    (*dst)[idx] = (*src)[offset + idx];
}

template<typename FieldT> 
__global__ void gpu_cal_sum(libstl::vector<FieldT>* data){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t bid = blockIdx.x;
    size_t tid = threadIdx.x;
    __shared__ FieldT smem[128];
    smem[tid] = (*data)[idx];
    __syncthreads();
    size_t BLOCK_SIZE = blockDim.x;
    for(int i=BLOCK_SIZE >> 1;i>0;i>>=1){
        if(tid < i){
            smem[tid] = smem[tid] + smem[tid + i];
        }
        __syncthreads();
    }
    if(tid == 0){
        (*data)[bid] = smem[tid];
    }

}


template<typename FieldT> 
void commit_verifier<FieldT>::eval(
    linear_encode<FieldT> linear_encode, merkle_tree<FieldT> mt, 
    libstl::vector<FieldT> C1, libstl::vector<FieldT> C1_trans, libstl::vector<FieldT> C2_trans, 
    libstl::vector<FieldT> c_gamma0, libstl::vector<FieldT> c_1, libstl::vector<FieldT> y_gamma0, libstl::vector<FieldT> y_1, 
    libstl::vector<FieldT> r0, libstl::vector<FieldT> r1, libstl::vector<FieldT> Root_idx
){  

    size_t random_idx = 2;

    // -----------------------------------------------------------
    // Ec(y_gamma0) == c_gamma0
    // Ec(y_1) == c_1
    // -----------------------------------------------------------

    libstl::vector<FieldT> c_gamma0_test;
    new (&c_gamma0_test) libstl::vector<FieldT>(2*k);
    linear_encode.encode(y_gamma0, 1, c_gamma0_test);
    // test1<<<1,1>>>(c_gamma0_test.gv);
    // test1<<<1,1>>>(c_gamma0.gv);

    libstl::vector<FieldT> c_1_test;
    new (&c_1_test) libstl::vector<FieldT>(2*k);
    linear_encode.encode(y_1, 1, c_1_test);
    // test1<<<1,1>>>(c_1_test.gv);
    // test1<<<1,1>>>(c_1.gv);

    size_t total_num = 0;
    size_t thread_num = 0;
    size_t block_num = 0;
    size_t num = 0;
    size_t offset = 0;

    // -----------------------------------------------------------
    // c_gamma0[idx] == gamma0 * C1_trans[idx,:]
    // c_1[idx] == r0 * C1_trans[idx,:]
    // -----------------------------------------------------------

    libstl::vector<FieldT> gamma0_C1;
    new (&gamma0_C1) libstl::vector<FieldT>(k);

    total_num = k;
    thread_num = 128;
    block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    offset = random_idx * k;
    gpu_cal_mul_offset<<<block_num, thread_num>>>(gamma0_C1.gv, gamma0.gv, C1_trans.gv, offset);
    num = k;
    while(num > 1){
        total_num = num;
        thread_num = 128;
        block_num = total_num / thread_num;
        if(block_num == 0){
            block_num = 1;
            thread_num = total_num;
        }
        gpu_cal_sum<<<block_num, thread_num>>>(gamma0_C1.gv);
        num /= 128;
    }
    // test1<<<1,1>>>(c_gamma0.gv);
    // test1<<<1,1>>>(gamma0_C1.gv);

    libstl::vector<FieldT> r0_C1;
    new (&r0_C1) libstl::vector<FieldT>(k);
    total_num = k;
    thread_num = 128;
    block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    offset = random_idx * k;
    gpu_cal_mul_offset<<<block_num, thread_num>>>(r0_C1.gv, r0.gv, C1_trans.gv, offset);
    num = k;
    while(num > 1){
        total_num = num;
        thread_num = 128;
        block_num = total_num / thread_num;
        if(block_num == 0){
            block_num = 1;
            thread_num = total_num;
        }
        gpu_cal_sum<<<block_num, thread_num>>>(r0_C1.gv);
        num /= 128;
    }
    // test1<<<1,1>>>(c_1.gv);
    // test1<<<1,1>>>(r0_C1.gv);

    // -----------------------------------------------------------
    // y == r1 * y1
    // -----------------------------------------------------------
    total_num = k;
    thread_num = 128;
    block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    offset = 0;
    gpu_cal_mul_offset<<<block_num, thread_num>>>(y.gv, r1.gv, y_1.gv, offset);
    num = k;
    while(num > 1){
        total_num = num;
        thread_num = 128;
        block_num = total_num / thread_num;
        if(block_num == 0){
            block_num = 1;
            thread_num = total_num;
        }
        gpu_cal_sum<<<block_num, thread_num>>>(y.gv);
        num /= 128;
    }
    // test1<<<1,1>>>(y.gv);

    // -----------------------------------------------------------
    // Ec(C1_trans[idx]) == Root_idx[idx]
    // -----------------------------------------------------------
    libstl::vector<FieldT> Ec_C1;
    libstl::vector<FieldT> one_C1_trans;
    libstl::vector<FieldT> Ri;
    new (&Ec_C1) libstl::vector<FieldT>(2*k);
    new (&one_C1_trans) libstl::vector<FieldT>(k);
    new (&Ri) libstl::vector<FieldT>(k);
    total_num = k;
    thread_num = 128;
    block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    offset = random_idx * k;
    gpu_copy_data_offset<<<block_num, thread_num>>>(one_C1_trans.gv, C1_trans.gv, offset);

    linear_encode.encode(one_C1_trans, 1, Ec_C1);
    mt.cal_tree(Ec_C1, Ri, 1);
    // test1<<<1,1>>>(Ri.gv);
    // test1<<<1,1>>>(Root_idx.gv);


    // c_gamma0_test.free();
    // c_1_test.free();
    // gamma0_C1.free();
    // r0_C1.free();
    // Ec_C1.free();
    // one_C1_trans.free();
    // Ri.free();


}



template<typename FieldT> 
void commit_verifier<FieldT>::eval(
    pipeline_linear_encode<FieldT> linear_encode, pipeline_merkle_tree<FieldT> mt, 
    libstl::vector<FieldT> C1, libstl::vector<FieldT> C1_trans, libstl::vector<FieldT> C2_trans, 
    libstl::vector<FieldT> c_gamma0, libstl::vector<FieldT> c_1, libstl::vector<FieldT> y_gamma0, libstl::vector<FieldT> y_1, 
    libstl::vector<FieldT> r0, libstl::vector<FieldT> r1, libstl::vector<FieldT> Root_idx
){  

    size_t random_idx = 2;

    // -----------------------------------------------------------
    // Ec(y_gamma0) == c_gamma0
    // Ec(y_1) == c_1
    // -----------------------------------------------------------

    libstl::vector<FieldT> c_gamma0_test;
    new (&c_gamma0_test) libstl::vector<FieldT>(2*k);
    linear_encode.encode(y_gamma0, 1, c_gamma0_test);
    // test1<<<1,1>>>(c_gamma0_test.gv);
    // test1<<<1,1>>>(c_gamma0.gv);

    libstl::vector<FieldT> c_1_test;
    new (&c_1_test) libstl::vector<FieldT>(2*k);
    linear_encode.encode(y_1, 1, c_1_test);
    // test1<<<1,1>>>(c_1_test.gv);
    // test1<<<1,1>>>(c_1.gv);

    size_t total_num = 0;
    size_t thread_num = 0;
    size_t block_num = 0;
    size_t num = 0;
    size_t offset = 0;

    // -----------------------------------------------------------
    // c_gamma0[idx] == gamma0 * C1_trans[idx,:]
    // c_1[idx] == r0 * C1_trans[idx,:]
    // -----------------------------------------------------------

    libstl::vector<FieldT> gamma0_C1;
    new (&gamma0_C1) libstl::vector<FieldT>(k);

    total_num = k;
    thread_num = 128;
    block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    offset = random_idx * k;
    gpu_cal_mul_offset<<<block_num, thread_num>>>(gamma0_C1.gv, gamma0.gv, C1_trans.gv, offset);
    num = k;
    while(num > 1){
        total_num = num;
        thread_num = 128;
        block_num = total_num / thread_num;
        if(block_num == 0){
            block_num = 1;
            thread_num = total_num;
        }
        gpu_cal_sum<<<block_num, thread_num>>>(gamma0_C1.gv);
        num /= 128;
    }
    // test1<<<1,1>>>(c_gamma0.gv);
    // test1<<<1,1>>>(gamma0_C1.gv);

    libstl::vector<FieldT> r0_C1;
    new (&r0_C1) libstl::vector<FieldT>(k);
    total_num = k;
    thread_num = 128;
    block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    offset = random_idx * k;
    gpu_cal_mul_offset<<<block_num, thread_num>>>(r0_C1.gv, r0.gv, C1_trans.gv, offset);
    num = k;
    while(num > 1){
        total_num = num;
        thread_num = 128;
        block_num = total_num / thread_num;
        if(block_num == 0){
            block_num = 1;
            thread_num = total_num;
        }
        gpu_cal_sum<<<block_num, thread_num>>>(r0_C1.gv);
        num /= 128;
    }
    // test1<<<1,1>>>(c_1.gv);
    // test1<<<1,1>>>(r0_C1.gv);

    // -----------------------------------------------------------
    // y == r1 * y1
    // -----------------------------------------------------------
    total_num = k;
    thread_num = 128;
    block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    offset = 0;
    gpu_cal_mul_offset<<<block_num, thread_num>>>(y.gv, r1.gv, y_1.gv, offset);
    num = k;
    while(num > 1){
        total_num = num;
        thread_num = 128;
        block_num = total_num / thread_num;
        if(block_num == 0){
            block_num = 1;
            thread_num = total_num;
        }
        gpu_cal_sum<<<block_num, thread_num>>>(y.gv);
        num /= 128;
    }
    // test1<<<1,1>>>(y.gv);

    // -----------------------------------------------------------
    // Ec(C1_trans[idx]) == Root_idx[idx]
    // -----------------------------------------------------------
    libstl::vector<FieldT> Ec_C1;
    libstl::vector<FieldT> one_C1_trans;
    libstl::vector<FieldT> Ri;
    new (&Ec_C1) libstl::vector<FieldT>(2*k);
    new (&one_C1_trans) libstl::vector<FieldT>(k);
    new (&Ri) libstl::vector<FieldT>(k);
    total_num = k;
    thread_num = 128;
    block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    offset = random_idx * k;
    gpu_copy_data_offset<<<block_num, thread_num>>>(one_C1_trans.gv, C1_trans.gv, offset);

    linear_encode.encode(one_C1_trans, 1, Ec_C1);
    mt.cal_tree(Ec_C1, Ri, 1);
    // test1<<<1,1>>>(Ri.gv);
    // test1<<<1,1>>>(Root_idx.gv);


    // c_gamma0_test.free();
    // c_1_test.free();
    // gamma0_C1.free();
    // r0_C1.free();
    // Ec_C1.free();
    // one_C1_trans.free();
    // Ri.free();


}




/*  -----------------------------------------------------------      */

template<typename FieldT> 
void commit_verifier<FieldT>::free(){
    gamma0.free();
    y.free();
}



/*  -----------------------------------------------------------      */

