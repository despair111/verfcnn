#ifndef MATRIX_CUH
#define MATRIX_CUH


template<typename FieldT>
class graph{
public:
    /*-----------------函数-----------------*/
    graph(size_t new_L, size_t new_R, size_t new_degree);

    /*-----------------数据-----------------*/

    size_t L;

    size_t R;

    size_t degree;

    size_t **neighbor;
    size_t **gpu_neighbor;

    size_t **r_neighbor;
    size_t **gpu_r_neighbor;

    size_t *now;

    size_t *r_num;
    size_t *cpu_r_num;

    libstl::vector<FieldT> *weight;

    libstl::vector<FieldT> *gpu_weight;

};


template<typename FieldT>
class matrix{
public:
    /*-----------------函数-----------------*/
    matrix(double new_alpha, double new_r, size_t new_n0, size_t new_C_degree, size_t new_D_degree, size_t new_row);

    libstl::vector<FieldT> encode_data(libstl::vector<FieldT> data);

    /*-----------------数据-----------------*/

    double alpha;

    double r;

    size_t n0;

    size_t C_degree;

    size_t D_degree;

    size_t init_row;

    size_t count;

    graph<FieldT> *C;

    graph<FieldT> *D;

};


#include "matrix.cu"

#endif 