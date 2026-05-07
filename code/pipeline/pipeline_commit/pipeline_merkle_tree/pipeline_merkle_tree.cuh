#ifndef __PIPELINE_MERKLE_TREE_CUH__
#define __PIPELINE_MERKLE_TREE_CUH__

#include <stdio.h>
#include <cmath>
#include "/data2/cyx/verfcnn/BatchZK/hash/hash.cuh"

using namespace libff;


template<typename FieldT>
class pipeline_merkle_tree{
public:
    /*----------------- function -----------------*/
    pipeline_merkle_tree() = default;
    pipeline_merkle_tree(size_t logn, size_t max_bsz);

    void cal_tree(libstl::vector<FieldT> src, libstl::vector<FieldT> res, size_t num);

    void free();

    /*----------------- data -----------------*/
    size_t logn;
    size_t n;
    size_t max_bsz;
    
    libstl::vector<FieldT> *data;

    size_t flag;
    // size_t gap;

};

#include "pipeline_merkle_tree.cu"

#endif 


