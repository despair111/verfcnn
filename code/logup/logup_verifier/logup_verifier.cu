#include "logup_verifier.cuh"


/*  -----------------------------------------------------------      */


template<typename FieldT> 
__global__ void cal_inv_2(FieldT *data){
    FieldT two = FieldT::from(2);
    data[0] = FieldT::inverse(two);
}

template<typename FieldT> 
__global__ void cal_inv_6(FieldT *data){
    FieldT six = FieldT::from(6);
    data[0] = FieldT::inverse(six);
}


template<typename FieldT> 
__global__ void gpu_gen_random_rn(FieldT *data, size_t num){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    data[idx] = FieldT::from(num);
}



template<typename FieldT> 
logup_verifier<FieldT>::logup_verifier(size_t logn){
    this->logn = logn;
    this->n = 1 << logn;


    cudaMalloc((void**)&receive_p, 2 * sizeof(FieldT));  
    cudaMalloc((void**)&receive_q, 2 * sizeof(FieldT));

    cudaMalloc((void**)&r_n, logn * sizeof(FieldT));

    gpu_gen_random_rn<<<1,logn>>>(r_n, 2);

    cudaMalloc((void**)&one_r, 1 * sizeof(FieldT));
    cudaMalloc((void**)&one_lambda, 1 * sizeof(FieldT));
    cudaMalloc((void**)&one_rho, 1 * sizeof(FieldT));

    cudaMalloc((void**)&inv_two, 1 * sizeof(FieldT));
    cudaMalloc((void**)&inv_six, 1 * sizeof(FieldT));

    cal_inv_2<<<1,1>>>(this->inv_two);
    cal_inv_6<<<1,1>>>(this->inv_six);

    cudaMalloc((void**)&res_p, 1 * sizeof(FieldT));
    cudaMalloc((void**)&res_q, 1 * sizeof(FieldT));
    cudaMalloc((void**)&res, 1 * sizeof(FieldT));

    cudaMalloc((void**)&res_abcd, 4 * sizeof(FieldT));

}



/*  -----------------------------------------------------------      */


template<typename FieldT> 
__global__ void gpu_set_receive_p_q(FieldT *dst, FieldT *src){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    dst[idx] = src[idx];
}


template<typename FieldT> 
void logup_verifier<FieldT>::read_send_p_q(FieldT *send_p, FieldT *send_q){
    gpu_set_receive_p_q<<<1,2>>>(receive_p, send_p);
    gpu_set_receive_p_q<<<1,2>>>(receive_q, send_q);
    // test0<<<1,1>>>(send_p);
    // test0<<<1,1>>>(send_q);
}





/*  -----------------------------------------------------------      */

template<typename FieldT> 
__global__ void gpu_cal_res_p_q(FieldT *res_p, FieldT *res_q, FieldT *receive_p, FieldT *receive_q, FieldT *one_r, FieldT *inv_two){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    FieldT f1 = FieldT::zero(); // f(1)
    FieldT f_1 = FieldT::zero(); // f(-1)
    if(idx == 0){
        f1 = receive_p[0];
        f_1 = receive_p[1];
        res_p[0] = ((f1-f_1) * one_r[0] + f1 + f_1) * inv_two[0];
    }else{
        f1 = receive_q[0];
        f_1 = receive_q[1];
        res_q[0] = ((f1-f_1) * one_r[0] + f1 + f_1) * inv_two[0];
    }
}


template<typename FieldT> 
__global__ void gpu_gen_random_r(FieldT *one_r){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    // one_r[idx] = FieldT::from(0) - FieldT::from(1);
    one_r[idx] = FieldT::from(2);
}

template<typename FieldT> 
__global__ void gpu_gen_random_lambda(FieldT *one_r){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    one_r[idx] = FieldT::from(2);
}


template<typename FieldT> 
__global__ void gpu_gen_random_rho(FieldT *one_r){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    // one_r[idx] = FieldT::from(0) - FieldT::from(1);
    one_r[idx] = FieldT::from(2);
}




template<typename FieldT> 
FieldT *logup_verifier<FieldT>::gen_random_r(){
    gpu_gen_random_r<<<1,1>>>(one_r);
    gpu_cal_res_p_q<<<1,2>>>(res_p, res_q, receive_p, receive_q, one_r, inv_two);
    // test0<<<1,1>>>(res_p);
    // test0<<<1,1>>>(receive_p);
    // test0<<<1,1>>>(res_q);
    // test0<<<1,1>>>(receive_q);
    return one_r;
}



/*  -----------------------------------------------------------      */


template<typename FieldT> 
__global__ void gpu_cal_res(FieldT *res_p, FieldT *res_q, FieldT *res, FieldT *one_lambda){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    res[idx] = res_p[idx] + res_q[idx] * one_lambda[idx];
}

template<typename FieldT> 
FieldT *logup_verifier<FieldT>::gen_random_lambda(){
    gpu_gen_random_lambda<<<1,1>>>(one_lambda);
    gpu_cal_res<<<1,1>>>(res_p, res_q, res, one_lambda);

    // test0<<<1,1>>>(res_p);
    // test0<<<1,1>>>(res_q);
    // test0<<<1,1>>>(res);
    return one_lambda;
}


/*  -----------------------------------------------------------      */

template<typename FieldT> 
FieldT *logup_verifier<FieldT>::gen_random_rho(){
    gpu_gen_random_rho<<<1,1>>>(one_rho);
    return one_rho;
}




/*  -----------------------------------------------------------      */
template<typename FieldT> 
__global__ void gpu_check_sumcheck_res(FieldT *poly_res, FieldT *res, size_t level, size_t inner){
    // if(inner == 0){
    //     printf("--------------------------------\n");
    // }
    // if(res[0] == poly_res[0] + poly_res[2]){
    //     printf("%d level %d inner sumcheck success!\n", (int)level, (int)inner);
    //     // printf("%lu\n", res[0]);
    //     // printf("%lu\n", poly_res[0] + poly_res[2]);
    // }else{
    //     printf("%d level %d inner sumcheck failed!\n", (int)level, (int)inner);
    //     // printf("%lu\n", res[0]);
    //     // printf("%lu\n", poly_res[0] + poly_res[2]);
    // }
}


template<typename FieldT> 
__global__ void gpu_cal_res_abcd(FieldT *poly_res, FieldT *res_abcd, FieldT *inv_two, FieldT *inv_six){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx == 0){
        res_abcd[idx] = (poly_res[1] + poly_res[1] + poly_res[1] + poly_res[3] - poly_res[0] - poly_res[2] - poly_res[2] - poly_res[2]) * inv_six[0];
    }else if(idx == 1){
        res_abcd[idx] = (poly_res[0] + poly_res[2] - poly_res[1] - poly_res[1]) * inv_two[0];
    }else if(idx == 2){
        res_abcd[idx] = (poly_res[2] + poly_res[2] + poly_res[2] + poly_res[2] + poly_res[2] + poly_res[2] - poly_res[0] - poly_res[0] - poly_res[1] - poly_res[1] - poly_res[1] - poly_res[3]) * inv_six[0];
    }else{
        res_abcd[idx] = poly_res[1];
    }
}


template<typename FieldT> 
__global__ void gpu_cal_next_res(FieldT *res, FieldT *res_abcd, FieldT *one_rho){
    res[0] = res_abcd[0] * one_rho[0] * one_rho[0] * one_rho[0] + res_abcd[1] * one_rho[0] * one_rho[0] + res_abcd[2] * one_rho[0] + res_abcd[3];
}

template<typename FieldT> 
void logup_verifier<FieldT>::check(FieldT *poly_res, size_t level, size_t inner){
    gpu_check_sumcheck_res<<<1,1>>>(poly_res, res, level, inner);
    gpu_cal_res_abcd<<<1,4>>>(poly_res, res_abcd, inv_two, inv_six);
    gpu_cal_next_res<<<1,1>>>(res, res_abcd, one_rho);
}


/*  -----------------------------------------------------------      */


template<typename FieldT> 
__global__ void gpu_final_check_logup(libstl::vector<FieldT> *open_res, FieldT *res){
    // if(res[0] == (*open_res)[0]){
    //     printf("logup final check success!\n");
    // }else{
    //     printf("logup final check failed!\n");
    //     printf("%lu\n", res[0]);
    //     printf("%lu\n", (*open_res)[0]);
    // }
}   


template<typename FieldT> 
void logup_verifier<FieldT>::final_check_q(libstl::vector<FieldT> open_res){
    gpu_final_check_logup<<<1,1>>>(open_res.gv, res_q);
}

template<typename FieldT> 
void logup_verifier<FieldT>::final_check_p(libstl::vector<FieldT> open_res){
    gpu_final_check_logup<<<1,1>>>(open_res.gv, res_p);
}



/*  -----------------------------------------------------------      */


template<typename FieldT> 
void logup_verifier<FieldT>::free(){
    cudaFree(receive_p);  
    receive_p = nullptr;
    cudaFree(receive_q);
    receive_q = nullptr;

    cudaFree(r_n);
    r_n = nullptr;
    cudaFree(one_r);
    one_r = nullptr;
    cudaFree(one_lambda);
    one_lambda = nullptr;
    cudaFree(one_rho);
    one_rho = nullptr;

    cudaFree(inv_two);
    inv_two = nullptr;
    cudaFree(inv_six);
    inv_six = nullptr;

    cudaFree(res_p);
    res_p = nullptr;
    cudaFree(res_q);
    res_q = nullptr;
    cudaFree(res);
    res = nullptr;

    cudaFree(res_abcd);  
    res_abcd = nullptr;
}



