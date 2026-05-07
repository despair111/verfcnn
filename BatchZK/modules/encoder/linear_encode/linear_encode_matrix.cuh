#ifndef LINEAR_ENCODE_MATRIX_CUH
#define LINEAR_ENCODE_MATRIX_CUH

#include "../../../fields/bigint.cuh"
#include "../../../fields/fp_e.cuh"
#include <stdio.h>
#include <cmath>
#include "../../../depends/libstl-cuda/vector.cuh"
#include "../../../depends/libstl-cuda/algorithm.cuh"
#include <cooperative_groups.h>
using namespace cooperative_groups;

using namespace libff;

template<typename FieldT>
class linear_encode_matrix{
public:
    /* 函数 */
    linear_encode_matrix(double alpha, double r, int n0, int cn, int dn, int row);

    libstl::vector<FieldT> encode(libstl::vector<FieldT> data);

    /* 数据 */
    double alpha;
    double r;
    int n0;
    int cn;
    int dn; 
    int init_row;

    int count;  // 缩小的放大矩阵的数量

    int *L_c;
    int *L_d;
    int *R_c;
    int *R_d;   // c是缩小 d是放大，记录矩阵的边长

    int *add_L_c;
    int *add_L_d;
    int *add_R_c;
    int *add_R_d;   // 对边长按照顺序进行叠加
    int *gpu_add_L_c;
    int *gpu_add_L_d;
    int *gpu_add_R_c; 
    int *gpu_add_R_d;   // gpu中的数据


    int num_rows;
    int num_cols;
    int half_num_rows;
    int half_num_cols;

    int **L_to_R;   // L到R的坐标
    int *L_to_R_num;   // L连到R的数量
    libstl::vector<FieldT> *L_to_R_weight;   // 权重
    int *R_to_L_num;   // R到L的数量

    int *add_R_to_L_num;  // 求和
    int *gpu_add_R_to_L_num;   // gpu中的使用
    int *d_row_offsets;   // 每一行有多少数据（叠加）

    int *d_column_indices;   // 每一个非0数据的位置
    libstl::vector<FieldT> d_values;   // 非0数据

    libstl::vector<FieldT> data_in;   // y = A * x的x
    libstl::vector<FieldT> temp;    // 用来暂时存储x
    libstl::vector<FieldT> data_out;  // y = A * x的y

    libstl::vector<FieldT> x;
    libstl::vector<FieldT> encode_res;

};



#include "linear_encode_matrix.cu"

#endif 