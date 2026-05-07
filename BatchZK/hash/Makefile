all:
	nvcc -arch=sm_35 -rdc=true -Xptxas="-v" --expt-extended-lambda ./test_hash.cu ../depends/libstl-cuda/memory.cu ../common/utils.cu ../mini-mp-cuda/mini-mp-cuda.cu  -o test_hash
