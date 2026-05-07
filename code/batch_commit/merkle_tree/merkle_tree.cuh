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
    merkle_tree(size_t logn, size_t max_bsz);

    void cal_tree(libstl::vector<FieldT> src, libstl::vector<FieldT> res, size_t num);

    void free();



    /*----------------- data -----------------*/
    size_t logn;
    size_t n;
    size_t max_bsz;

    libstl::vector<FieldT> *data;
    size_t flag;

    // libstl::vector<FieldT> res;

};

#include "merkle_tree.cu"

#endif 


