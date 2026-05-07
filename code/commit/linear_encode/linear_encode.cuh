#ifndef __LINEAR_ENCODE_CUH__
#define __LINEAR_ENCODE_CUH__

#include <stdio.h>
#include <cmath>

using namespace libff;


template<typename FieldT>
class linear_encode{
public:
    /*----------------- function -----------------*/
    linear_encode() = default;
    linear_encode(size_t n, size_t n0, double alpha, double r, size_t cn, size_t dn);

    libstl::vector<FieldT> encode(libstl::vector<FieldT> data);


    /*----------------- data -----------------*/
    size_t n;
    size_t n0;
    double alpha;
    double r;
    size_t cn;
    size_t dn;

    size_t count;  // 代表一共需要多少次的缩小以及扩大

    size_t* L;
    size_t* R;

    libstl::vector<FieldT> *d_values;
    int **d_row_offsets;
    int **d_column_indices;
    size_t *nonzero;

    libstl::vector<FieldT> *res;

};

#include "linear_encode.cu"

#endif 


