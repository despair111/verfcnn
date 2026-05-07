all:
	nvcc -arch=sm_80 -rdc=true --expt-extended-lambda ./sumcheck.cu ../../depends/libstl-cuda/memory.cu ../../common/utils.cu ../../mini-mp-cuda/mini-mp-cuda.cu  -o sumcheck

test:
	nvcc -o sumcheck -I. -I.. -I../.. -I../sumcheck sumcheck.cu -std=c++17