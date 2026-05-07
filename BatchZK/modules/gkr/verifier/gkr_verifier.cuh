#ifndef __GKR_VERIFIER_CUH__
#define __GKR_VERIFIER_CUH__

#include "../../../fields/bigint.cuh"
#include "../../../fields/fp_e.cuh"
#include <stdio.h>
#include <cmath>

using namespace libff;

template<typename FieldT>
class gkr_verifier_module{
public:
    /*----------------- function -----------------*/
    gkr_verifier_module(size_t data_cur_n, size_t data_before_n, size_t type, cudaStream_t *stream_cal, cudaStream_t *stream_host_to_dev, cudaStream_t *stream_dev_to_host);

    void read_data(libstl::vector<FieldT> new_data, size_t type);

    FieldT *gen_g0();  // 生成g0

    void cal_V0_g0();  // 计算V0(g0)

    void phase_one_first();  // 第一个sumcheck协议的phase_one

    void phase_two_first();  // 第一个sumcheck协议的phase_two

    void read_V_u(FieldT *new_V_u);   // 读取V(u)

    void read_V_v(FieldT *new_V_v);

    void read_final_res();

    void get_u();

    void get_v();

    void final_check(size_t i);

    FieldT *gen_alpha_beta();

    void cal_left_value_first(FieldT *V_u_before, FieldT *V_v_before);

    void read_g_u_v_before(FieldT *new_g_u_before, FieldT *new_g_v_before);

    void phase_one();

    void phase_two();
    
    /*----------------- data -----------------*/
    size_t data_cur_n;
    size_t data_before_n;
    size_t type;

    libstl::vector<FieldT> data_input;
    libstl::vector<FieldT> data_output;

    FieldT **g0;   // g0
    FieldT **g0_once;   // 每次产生一位的情况

    FieldT *left_value_first;  // 第一次sumcheck的左边的值
    FieldT *left_value_second;

    libstl::vector<FieldT> V0_g0_temp;
    libstl::vector<FieldT> add_temp;

    size_t sum_bytes_V0_g0;
    void* sum_storage_V0_g0;

    size_t sum_bytes_add;
    void* sum_storage_add;

    FieldT **V_u;
    FieldT *V_v;

    FieldT **g_u_once;  // 一位一位的
    FieldT *v;
    FieldT **u;

    FieldT *final_res;

    libstl::vector<FieldT> *second_G;
    libstl::vector<FieldT> *gpu_second_G;

    libstl::vector<FieldT> *U;
    libstl::vector<FieldT> *gpu_U;

    libstl::vector<FieldT> mul_g_V_u;
    libstl::vector<FieldT> add_g_V_u;
    libstl::vector<FieldT> add_g_u;

    FieldT *mul_g_V_u_value;
    FieldT *add_g_V_u_value; 
    FieldT *add_g_u_value;

    FieldT **alpha_beta;  // 0:alpha  1:beta

    FieldT **g_u_before;
    FieldT **g_v_before;

    libstl::vector<FieldT> *G1_before;
    libstl::vector<FieldT> *gpu_G1_before;
    libstl::vector<FieldT> *G2_before;
    libstl::vector<FieldT> *gpu_G2_before;

    sumcheck_verifier<FieldT>* sumcheck_v;  // 一共两个

    cudaStream_t stream_cal;
    cudaStream_t stream_host_to_dev;
    cudaStream_t stream_dev_to_host;

};


template<typename FieldT>
class gkr_verifier{
public:
    /*----------------- function -----------------*/
    gkr_verifier(size_t data_num, size_t* data_n, cudaStream_t *stream_cal, cudaStream_t *stream_host_to_dev, cudaStream_t *stream_dev_to_host);

    void read_data(libstl::vector<FieldT> new_data_input, libstl::vector<FieldT> new_data_output);

    void read_root(FieldT *data);

    /*----------------- data -----------------*/
    size_t data_num;
    size_t *data_n;

    FieldT *root;

    gkr_verifier_module<FieldT> *verifier_module;

};


#include "gkr_verifier.cu"

#endif 
