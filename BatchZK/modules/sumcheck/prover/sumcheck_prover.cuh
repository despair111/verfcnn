#ifndef __SUMCHECK_PROVER_CUH__
#define __SUMCHECK_PROVER_CUH__

#include "../../../fields/bigint.cuh"
#include "../../../fields/fp_e.cuh"
#include <stdio.h>
#include <cmath>

using namespace libff;


template<typename FieldT>
class sumcheck_prover_module{
public:
    /*----------------- function -----------------*/
    sumcheck_prover_module() = default;
    sumcheck_prover_module(size_t exp, size_t n, size_t max_exp, cudaStream_t stream_cal, cudaStream_t stream_host_to_dev, cudaStream_t stream_dev_to_host);

    void read_data(Item<FieldT> items);

    void cal_poly(FieldT *rv);

    void updata_data(FieldT *r);

    /*----------------- data -----------------*/
    size_t n;
    size_t exp;
    size_t max_exp;

    libstl::vector<FieldT> *data;
    libstl::vector<FieldT> *gpu_data;

    libstl::vector<FieldT> *new_data;
    libstl::vector<FieldT> *gpu_new_data;   // 存储read数据的指针

    libstl::vector<FieldT> *data_next;
    libstl::vector<FieldT> *gpu_data_next;

    libstl::vector<FieldT> *data0;
    libstl::vector<FieldT> *gpu_data0;

    libstl::vector<FieldT> *data1;
    libstl::vector<FieldT> *gpu_data1;

    libstl::vector<FieldT> *data_seg;  // 将需要求和的数据进行划分
    libstl::vector<FieldT> *gpu_data_seg;

    FieldT **res;
    FieldT **gpu_res;

    size_t now;

    cudaStream_t stream_cal;
    cudaStream_t stream_host_to_dev;
    cudaStream_t stream_dev_to_host;

    // cpu_mem **cpu_data;

    size_t place;

};


template<typename FieldT>
class sumcheck_prover{
public:
    /*----------------- function -----------------*/
    sumcheck_prover() = default;
    sumcheck_prover(size_t item_num, size_t exp[], size_t n, size_t max_exp, cudaStream_t stream_cal, cudaStream_t stream_host_to_dev, cudaStream_t stream_dev_to_host);

    void read_data(Item<FieldT> items[]);

    FieldT **cal_poly(FieldT *rv);

    void get_random_value(FieldT *rv);

    /*----------------- data -----------------*/
    size_t n;
    size_t item_num;
    size_t max_exp;

    sumcheck_prover_module<FieldT>* prover_module;

    FieldT **res;

    FieldT **gpu_res;

    cudaStream_t stream_cal;
    cudaStream_t stream_host_to_dev;
    cudaStream_t stream_dev_to_host;
    
};

#include "sumcheck_prover.cu"

#endif 
