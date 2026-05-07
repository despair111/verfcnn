all:
	nvcc -arch=sm_80 -rdc=true --expt-extended-lambda ./merkle.cu ../../depends/libstl-cuda/memory.cu ../../common/utils.cu ../../mini-mp-cuda/mini-mp-cuda.cu  -o merkle
