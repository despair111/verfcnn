#ifndef __PIPELINE_LINEAR_ENCODE_CUH__
#define __PIPELINE_LINEAR_ENCODE_CUH__

#include <stdio.h>
#include <cmath>

using namespace libff;


template<typename FieldT>
class pipeline_linear_encode{
public:
    /*----------------- function -----------------*/
    pipeline_linear_encode() = default;
    pipeline_linear_encode(size_t n, size_t n0, double alpha, double r, size_t cn, size_t dn, size_t max_bsz);

    void encode(libstl::vector<FieldT> data, size_t batch_size, libstl::vector<FieldT> output, libstl::vector<FieldT> output_trans);
    void encode(libstl::vector<FieldT> data, size_t batch_size, libstl::vector<FieldT> output);

    /*----------------- data -----------------*/
    size_t n;
    size_t n0;
    double alpha;
    double r;
    size_t cn;
    size_t dn;
    size_t max_bsz;

    size_t count;  // 代表一共需要多少次的缩小以及扩大

    size_t* L;
    size_t* R;
    size_t* gpu_L;
    size_t* gpu_R;

    size_t *pre_L;
    size_t *pre_R;
    size_t* gpu_pre_L;
    size_t* gpu_pre_R;


    libstl::vector<FieldT> *res;

    libstl::vector<FieldT> *d_values;
    int **d_row_offsets;
    int **d_column_indices;
    size_t *nonzero;

    libstl::vector<FieldT> *gpu_res;
    libstl::vector<FieldT> *gpu_d_values;
    int **gpu_d_row_offsets;
    int **gpu_d_column_indices;

    size_t flag;

};

#include "pipeline_linear_encode.cu"

#endif 


