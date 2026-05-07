#ifndef __CONV_PROVER_CUH__
#define __CONV_PROVER_CUH__

#include <stdio.h>
#include <cmath>


using namespace libff;


template<typename FieldT>
class conv_prover{
public:
    /*----------------- function -----------------*/
    conv_prover() = default;
    conv_prover(size_t c, size_t d, size_t N, size_t K, size_t u);

    void read_data(libstl::vector<FieldT> X,libstl::vector<FieldT> W, libstl::vector<FieldT> B);

    void get_rd(FieldT *rd);

    FieldT *cal_S_XW();

    void updata_X(FieldT *r);

    void updata_W(FieldT *r);

    void free();


    /*----------------- data -----------------*/
    size_t c;
    size_t d; 
    size_t N; 
    size_t K; 
    size_t u;

    size_t logc;
    size_t logd;
    size_t logN;
    size_t logK;

    FieldT* rd;

    libstl::vector<FieldT> X;  // 输入矩阵
    libstl::vector<FieldT> B_X;  // 输入矩阵对应的beta值
    libstl::vector<FieldT> W;  // 权重矩阵
    libstl::vector<FieldT> B_W;  // 权重矩阵对应的beta值

    libstl::vector<FieldT> *X_c;  // 用于计算Sxw的中间矩阵
    libstl::vector<FieldT> *W_c;  

    // libstl::vector<FieldT> X_c_res;
    // libstl::vector<FieldT> W_c_res;

    libstl::vector<FieldT> S_XW_value;

    FieldT* S_XW;

    size_t flag_x;
    size_t flag_w;

    size_t x_num;
    size_t w_num;


};

#include "conv_prover.cu"

#endif 


