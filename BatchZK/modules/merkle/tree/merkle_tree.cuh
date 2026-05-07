#ifndef __MERKLE_TREE_CUH__
#define __MERKLE_TREE_CUH__

#include "../../../fields/bigint.cuh"
#include "../../../fields/fp_e.cuh"
#include <stdio.h>
#include <cmath>
#include "../../../hash/hash.cuh"

using namespace libff;



template<typename FieldT>
class merkle_tree{
public:
    /*----------------- function -----------------*/
    merkle_tree(size_t n);

    void read_data(libstl::vector<FieldT> new_data);

    void create_tree();

    void check_tree(size_t check_num, size_t *idx);

    /*----------------- data -----------------*/
    size_t n;

    // libstl::vector<FieldT> *data;

    // libstl::vector<FieldT> *gpu_data;

    libstl::vector<FieldT> data;

    libstl::vector<FieldT> next_data;

    libstl::vector<FieldT> new_data;

    libstl::vector<FieldT> data1;

    libstl::vector<FieldT> data2;

    libstl::vector<FieldT> check_data_total;

    size_t current;

    size_t **check_order;  // 用来判断进入哈希函数，哪个数据在前

    size_t **gpu_check_order;   // gpu中使用的方法
    
};

#include "merkle_tree.cu"

#endif 
