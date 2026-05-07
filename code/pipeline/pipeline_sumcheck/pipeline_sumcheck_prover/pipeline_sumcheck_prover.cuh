#ifndef __PIPELINE_SUMCHECK_PROVER_CUH__
#define __PIPELINE_SUMCHECK_PROVER_CUH__

#include <stdio.h>
#include <cmath>

using namespace libff;


template<typename FieldT>
class pipeline_sumcheck_prover{
public:
    /*----------------- function -----------------*/
    pipeline_sumcheck_prover() = default;
    pipeline_sumcheck_prover(size_t logn);

    void read_data(libstl::vector<FieldT> src_A, size_t total_num);
    void read_data(libstl::vector<FieldT> src_A, libstl::vector<FieldT> src_B, size_t total_num);
    void read_data(libstl::vector<FieldT> src_A, libstl::vector<FieldT> src_B, libstl::vector<FieldT> src_C, size_t total_num);
    
    FieldT *cal_pipeline_poly(FieldT *one_rv, size_t type);

    /*----------------- data -----------------*/
    size_t logn;
    size_t n;

    libstl::vector<FieldT> *A;
    libstl::vector<FieldT> *B;
    libstl::vector<FieldT> *C;

    libstl::vector<FieldT> *data0;
    libstl::vector<FieldT> *data1;
    libstl::vector<FieldT> *data2;
    libstl::vector<FieldT> *data3;

    FieldT *res;

    size_t flag;
    size_t data_flag;

};




#include "pipeline_sumcheck_prover.cu"

#endif 


