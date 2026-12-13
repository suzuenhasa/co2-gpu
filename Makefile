NVCC      = /usr/local/cuda-11.8/bin/nvcc
CONDA     = /home/suzunik/anaconda3
NVFLAGS   = -O3 -arch=sm_75 -std=c++17 -I$(CONDA)/include -L$(CONDA)/lib -Xlinker -rpath,$(CONDA)/lib
LIBS      = -lhdf5 -lpthread

all: bin/co2-swath-gpu

bin/co2-swath-gpu: cuda/co2_swath_gpu.cu cuda/co2_rt_vector.cuh cuda/co2_hdf5.hpp
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) cuda/co2_swath_gpu.cu -o $@ $(LIBS)

clean:
	rm -rf bin
