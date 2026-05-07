#ifndef __MERKLE_TREE_CUH__
#define __MERKLE_TREE_CUH__

#include <stdio.h>
#include <cmath>
#include "/data2/cyx/verfcnn/BatchZK/hash/hash.cuh"

using namespace libff;


template<typename FieldT>
class merkle_tree{
public:
    /*----------------- function -----------------*/
    merkle_tree() = default;
    merkle_tree(size_t logn);

    FieldT* cal_tree(libstl::vector<FieldT> src, size_t num);



    /*----------------- data -----------------*/
    size_t logn;
    size_t n;

    libstl::vector<FieldT> *data;
    size_t flag;

    FieldT *res;

};

#include "merkle_tree.cu"

#endif 


