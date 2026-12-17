NVCC      = /usr/local/cuda-11.8/bin/nvcc
CONDA     = /home/suzunik/anaconda3
S3_FLAGS  := $(shell if [ \( -f "$(CONDA)/include/curl/curl.h" -o -f "/usr/include/x86_64-linux-gnu/curl/curl.h" -o -f "/usr/include/curl/curl.h" \) -a \( -f "/usr/include/openssl/hmac.h" -o -f "$(CONDA)/include/openssl/hmac.h" \) ]; then echo "-DHAVE_S3_VFD -lcurl -lcrypto"; fi)
NVFLAGS   = -O3 -arch=sm_75 -std=c++17 -I$(CONDA)/include -L$(CONDA)/lib -Xlinker -rpath,$(CONDA)/lib
LIBS      = -lhdf5 -lpthread $(S3_FLAGS)

all: bin/co2-swath-gpu

bin/co2-swath-gpu: cuda/co2_swath_gpu.cu cuda/co2_rt_vector.cuh cuda/co2_hdf5.hpp cuda/df64.cuh cuda/s5p_s3_vfd.hpp
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) cuda/co2_swath_gpu.cu -o $@ $(LIBS)

clean:
	rm -rf bin
