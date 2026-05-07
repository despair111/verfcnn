# all:
# 	nvcc -arch=sm_80 -rdc=true --expt-extended-lambda ./pcs.cu /data2/cyx/verfcnn/BatchZK/depends/libstl-cuda/memory.cu /data2/cyx/verfcnn/BatchZK/common/utils.cu /data2/cyx/verfcnn/BatchZK/mini-mp-cuda/mini-mp-cuda.cu  -o pcs

# all:
# 	nvcc -arch=sm_80 -rdc=true --expt-extended-lambda ./merkle.cu /data2/cyx/verfcnn/BatchZK/depends/libstl-cuda/memory.cu /data2/cyx/verfcnn/BatchZK/common/utils.cu /data2/cyx/verfcnn/BatchZK/mini-mp-cuda/mini-mp-cuda.cu  -o merkle

all:
	nvcc -arch=sm_80 -rdc=true --expt-extended-lambda ./linear.cu /data2/cyx/verfcnn/BatchZK/depends/libstl-cuda/memory.cu /data2/cyx/verfcnn/BatchZK/common/utils.cu /data2/cyx/verfcnn/BatchZK/mini-mp-cuda/mini-mp-cuda.cu  -o linear

sumcheck:
	nvcc -arch=sm_80 -rdc=true --expt-extended-lambda ./sumcheck.cu /data2/cyx/verfcnn/BatchZK/depends/libstl-cuda/memory.cu /data2/cyx/verfcnn/BatchZK/common/utils.cu /data2/cyx/verfcnn/BatchZK/mini-mp-cuda/mini-mp-cuda.cu  -o sumcheck

test:
	nvcc -o sumcheck -I. -I.. -I../.. -I../sumcheck sumcheck.cu -std=c++17