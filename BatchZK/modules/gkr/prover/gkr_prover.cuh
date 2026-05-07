#ifndef __GKR_PROVER_CUH__
#define __GKR_PROVER_CUH__

#include "../../../fields/bigint.cuh"
#include "../../../fields/fp_e.cuh"
#include <stdio.h>
#include <cmath>

using namespace libff;

template<typename FieldT>
class gkr_prover_module{
public:
    /*----------------- function -----------------*/
    gkr_prover_module(size_t data_cur_n, size_t data_before_n, size_t type, cudaStream_t *stream_cal, cudaStream_t *stream_host_to_dev, cudaStream_t *stream_dev_to_host);

    void read_data(libstl::vector<FieldT> data1, libstl::vector<FieldT> data2);

    void read_g0(FieldT *g0);

    void phase_one_first();   // 第一个sumcheck协议的phase_one

    void phase_two_first();   // 第一个sumcheck协议的phase_two

    FieldT *get_V_u();

    FieldT *get_V_v();

    void read_g_v_once();

    void read_alpha_beta(FieldT *data);

    void cal_G1_G2_before_first(libstl::vector<FieldT> G1, libstl::vector<FieldT> G2);

    void read_g_u_v_before(FieldT *new_g_u_before, FieldT *new_g_v_before);

    void phase_one();

    void phase_two();

    /*----------------- data -----------------*/
    size_t data_cur_n;
    size_t data_before_n;
    size_t type;

    libstl::vector<FieldT> data1;   // 第一个sumcheck过程
    libstl::vector<FieldT> data2;   // 第二个sumcheck过程

    FieldT **g0_once;   // 每次产生一位的情况

    libstl::vector<FieldT> *first_G;
    libstl::vector<FieldT> *gpu_first_G;

    libstl::vector<FieldT> *second_G;
    libstl::vector<FieldT> *gpu_second_G;

    libstl::vector<FieldT> *G1;
    libstl::vector<FieldT> *gpu_G1;

    libstl::vector<FieldT> *G2;
    libstl::vector<FieldT> *gpu_G2;

    libstl::vector<FieldT> *U;
    libstl::vector<FieldT> *gpu_U;

    libstl::vector<FieldT> mul_g_V_y;
    libstl::vector<FieldT> add_g_V_y;
    libstl::vector<FieldT> add_g;

    libstl::vector<FieldT> mul_g_V_u;
    libstl::vector<FieldT> add_g_V_u;
    libstl::vector<FieldT> add_g_u;

    libstl::vector<FieldT> G1_G2_before_first;
    libstl::vector<FieldT> G1_G2_before_second;

    FieldT *V_u;
    FieldT *V_v;

    FieldT **g_u_once;
    FieldT *g_v_once;

    FieldT **alpha_beta;  // 0:alpha  1:beta

    FieldT **g_u_before;
    FieldT **g_v_before;

    libstl::vector<FieldT> *G1_before;
    libstl::vector<FieldT> *gpu_G1_before;
    libstl::vector<FieldT> *G2_before;
    libstl::vector<FieldT> *gpu_G2_before;

    sumcheck_prover<FieldT>* sumcheck_p;

    cudaStream_t stream_cal;
    cudaStream_t stream_host_to_dev;
    cudaStream_t stream_dev_to_host;

};


template<typename FieldT>
class gkr_prover{
public:
    /*----------------- function -----------------*/
    gkr_prover(size_t data_num, size_t* data_n, cudaStream_t *stream_cal, cudaStream_t *stream_host_to_dev, cudaStream_t *stream_dev_to_host);

    void read_data(libstl::vector<FieldT> *data1, libstl::vector<FieldT> *data2);

    /*----------------- data -----------------*/
    size_t data_num;
    size_t *data_n;

    gkr_prover_module<FieldT> *prover_module;

    cudaStream_t stream_cal;
    cudaStream_t stream_host_to_dev;
    cudaStream_t stream_dev_to_host;
};


#include "gkr_prover.cu"

#endif 
