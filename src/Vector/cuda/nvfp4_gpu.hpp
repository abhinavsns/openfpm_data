/*
 * nvfp4_gpu.hpp
 *
 * GPU storage in NVFP4: 4-bit E2M1 values, one unsigned E4M3 scale every 16 values and one float
 * scale for the full container.
 */

#ifndef NVFP4_GPU_HPP_
#define NVFP4_GPU_HPP_

#include "Vector/map_vector.hpp"

// The FP4 types exist only in CUDA 13 (and with the CUDA backend)
#if defined(__NVCC__) && defined(CUDART_VERSION) && CUDART_VERSION >= 13000 && !defined(CUDA_ON_CPU) && !defined(__HIP__)

#define OPENFPM_HAVE_NVFP4

#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cmath>
#include <stdexcept>
#include <type_traits>
#include "util/cuda/reduce_ofp.cuh"

namespace openfpm
{
	//! values that share one scale
	constexpr size_t nvfp4_block = 16;

	//! maximum of the E2M1 and E4M3 formats
	constexpr float nvfp4_max_e2m1 = 6.0f;
	constexpr float nvfp4_max_e4m3 = 448.0f;

	/*! \brief Kernel view of nvfp4_gpu, it can be read element by element
	 *
	 * The scales of a matrix (tiled) have the layout that cuBLASLt expects for
	 * CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3. It pads outer to 128, so properties store them compact
	 *
	 */
	class nvfp4_gpu_ker
	{
		unsigned char * data;
		unsigned char * scale;
		size_t n_inner;
		size_t n_outer;
		size_t ld;
		float t_scale;
		bool tiled;

	public:

		nvfp4_gpu_ker(unsigned char * data, unsigned char * scale, size_t n_inner, size_t n_outer, size_t ld, float t_scale, bool tiled)
		:data(data),scale(scale),n_inner(n_inner),n_outer(n_outer),ld(ld),t_scale(t_scale),tiled(tiled)
		{}

		__device__ __host__ size_t inner() const {return n_inner;}
		__device__ __host__ size_t outer() const {return n_outer;}

		//! number of elements, so that it can be used like the other vectors
		__device__ __host__ size_t size() const {return n_inner;}

		//! position of the scale of the block that contain (i,j). If tiled, tiles of 128 x 4 scales, row-major
		__device__ __host__ size_t scaleOffset(size_t i, size_t j) const
		{
			size_t sf = i / nvfp4_block;

			if (!tiled)	{return sf + j * (ld / nvfp4_block);}

			size_t o = j % 128;

			return ((j / 128) * (ld / nvfp4_block) + (sf / 4) * 4) * 128 + (o % 32) * 16 + (o / 32) * 4 + sf % 4;
		}

		//! scale of the block that contain (i,j)
		__device__ __host__ float getScale(size_t i, size_t j) const
		{
			__nv_fp8_e4m3 s;
			s.__x = scale[scaleOffset(i,j)];

			return (float)s * t_scale;
		}

		//! value i of the component j
		__device__ __host__ float get(size_t i, size_t j = 0) const
		{
			unsigned char b = data[(i + j*ld) / 2];

			__nv_fp4_e2m1 v;
			v.__x = (i % 2)?(b >> 4):(b & 0xF);

			return (float)v * getScale(i,j);
		}

		/*! \brief Write one full block
		 *
		 * A block is the smallest unit that can be written: do not write the same block from two threads
		 *
		 * \param i first value of the block (multiple of 16)
		 * \param j component
		 * \param v 16 values
		 * \param max maximum of the absolute values in v
		 *
		 */
		__device__ __host__ void setBlock(size_t i, size_t j, const float (& v)[nvfp4_block], float max)
		{
			__nv_fp8_e4m3 s(max / (nvfp4_max_e2m1 * t_scale));
			scale[scaleOffset(i,j)] = s.__x;

			float sf = (float)s * t_scale;

			for (size_t k = 0 ; k < nvfp4_block ; k += 2)
			{
				// a block too small for the range of the scales become zero
				float2 p = make_float2(0.0f,0.0f);
				if (sf > 0.0f)	{p = make_float2(v[k] / sf, v[k+1] / sf);}

				data[(i + k + j*ld) / 2] = __nv_fp4x2_e2m1(p).__x;
			}
		}
	};

	//! Access a scalar or one-dimensional array property as (element,component)
	template<unsigned int prp, bool is_array, typename vector_ker>
	struct nvfp4_prp_access
	{
		vector_ker v;

		__device__ float get(size_t i, size_t j) const
		{
			if constexpr (is_array)	{return v.template get<prp>(i)[j];}
			else	{return v.template get<prp>(i);}
		}

		__device__ void set(size_t i, size_t j, float val)
		{
			if constexpr (is_array)	{v.template get<prp>(i)[j] = val;}
			else	{v.template get<prp>(i) = val;}
		}
	};

	//! Access the property prp as a column-major matrix with ld rows
	template<unsigned int prp, typename vector_ker>
	struct nvfp4_dense_access
	{
		vector_ker v;
		size_t ld;

		__device__ float get(size_t i, size_t j) const	{return v.template get<prp>(i + j*ld);}
		__device__ void set(size_t i, size_t j, float val)	{v.template get<prp>(i + j*ld) = val;}
	};

	template<typename src_type>
	__device__ inline float nvfp4_read_block(const src_type & src, size_t i, size_t j, size_t n_inner, float (& v)[nvfp4_block])
	{
		float max = 0.0f;

		for (size_t k = 0 ; k < nvfp4_block ; k++)
		{
			v[k] = (i + k < n_inner)?src.get(i+k,j):0.0f;
			max = fmaxf(max,fabsf(v[k]));
		}

		return max;
	}

	template<typename src_type, typename max_type>
	__global__ void nvfp4_block_max(src_type src, max_type max, size_t n_inner, size_t n_blk)
	{
		size_t b = threadIdx.x + (size_t)blockIdx.x * blockDim.x;

		if (b >= max.size())	{return;}

		float v[nvfp4_block];
		max.template get<0>(b) = nvfp4_read_block(src,(b % n_blk)*nvfp4_block,b / n_blk,n_inner,v);
	}

	template<typename src_type>
	__global__ void nvfp4_encode(src_type src, nvfp4_gpu_ker dst, size_t n_blk)
	{
		size_t b = threadIdx.x + (size_t)blockIdx.x * blockDim.x;

		if (b >= n_blk * dst.outer())	{return;}

		size_t i = (b % n_blk)*nvfp4_block;
		size_t j = b / n_blk;

		float v[nvfp4_block];
		float max = nvfp4_read_block(src,i,j,dst.inner(),v);

		dst.setBlock(i,j,v,max);
	}

	template<typename dst_type>
	__global__ void nvfp4_decode(nvfp4_gpu_ker src, dst_type dst)
	{
		size_t e = threadIdx.x + (size_t)blockIdx.x * blockDim.x;

		if (e >= src.inner() * src.outer())	{return;}

		size_t i = e % src.inner();
		size_t j = e / src.inner();

		dst.set(i,j,src.get(i,j));
	}

	/*! \brief Values in NVFP4 on the GPU
	 *
	 * It contain inner x outer values. Blocks of 16 consecutive values along inner share one scale.
	 *
	 * - particle properties: inner is the number of particles, outer the number of components
	 * - matrices: inner is the dimension that a matrix multiplication contract, see nvfp4_gemm
	 *
	 * The precision is relative to the largest value of each block: a value smaller than about 1/24 of it
	 * become zero. For particles, neighborhood values should be close in memory (sorted particles).
	 *
	 * The content is a copy: encode again after the source change, or after map().
	 *
	 */
	class nvfp4_gpu
	{
		typedef openfpm::vector_gpu<aggregate<unsigned char>> bytes;

		bytes data;
		bytes scale;
		openfpm::vector_gpu<aggregate<float>> blk_max;
		CudaMemory red;

		size_t n_inner = 0;
		size_t n_outer = 0;
		size_t ld = 0;
		float t_scale = 1.0f;
		bool tiled = false;

		template<unsigned int prp, typename vector_type>
		struct prp_info
		{
			typedef typename boost::mpl::at<typename vector_type::value_type::type,boost::mpl::int_<prp>>::type type;

			static_assert(std::rank<type>::value <= 1,"NVFP4 supports scalar and one-dimensional array properties");

			static constexpr bool is_array = std::rank<type>::value == 1;
			static constexpr size_t components = is_array?std::extent<type>::value:1;
		};

		static ite_gpu<1> iterator(size_t n)
		{
			constexpr size_t thr = 256;

			if (n > (size_t)std::numeric_limits<int>::max())
			{throw std::runtime_error("nvfp4_gpu: too many elements for one kernel launch");}

			ite_gpu<1> ite;
			ite.thr = dim3(thr);
			ite.wthr = dim3((n + thr - 1) / thr);
			return ite;
		}

		template<typename src_type>
		void encode_impl(src_type src, size_t inner, size_t outer, bool matrix, gpu::ofp_context_t & gpuContext)
		{
			resize(inner,outer,matrix);

			if (inner == 0 || outer == 0)	{return;}

			size_t n_blk = (n_inner + nvfp4_block - 1) / nvfp4_block;

			blk_max.resize(n_blk*n_outer);
			auto ite = iterator(n_blk*n_outer);

			CUDA_LAUNCH(nvfp4_block_max,ite,src,blk_max.toKernel(),n_inner,n_blk);

			red.allocate(sizeof(float));
			openfpm::reduce((float *)blk_max.template getDeviceBuffer<0>(),blk_max.size(),(float *)red.getDevicePointer(),
			                gpu::maximum_t<float>(),gpuContext);
			red.deviceToHost();

			float max = *(float *)red.getPointer();

			if (!std::isfinite(max))
			{throw std::runtime_error("nvfp4_gpu: the values to encode are not finite");}

			t_scale = max / (nvfp4_max_e2m1 * nvfp4_max_e4m3);

			// everything is (almost) zero
			if (t_scale < std::numeric_limits<float>::min())	{t_scale = 1.0f;}

			CUDA_LAUNCH(nvfp4_encode,ite,src,toKernel(),n_blk);
		}

	public:

		//! Set the size, all the values are zero. If matrix is true it can be used in nvfp4_gemm
		void resize(size_t inner, size_t outer = 1, bool matrix = false)
		{
			tiled = matrix;
			n_inner = inner;
			n_outer = outer;
			ld = (inner + 63) / 64 * 64;
			t_scale = 1.0f;

			data.resize(ld / 2 * outer);
			scale.resize((tiled?(outer + 127) / 128 * 128:outer) * (ld / nvfp4_block));

			if (data.size() == 0)	{return;}

			// the padding must be zero
			cudaError_t e = cudaMemset(getData(),0,data.size());
			if (e == cudaSuccess)	{e = cudaMemset(getScales(),0,scale.size());}
			if (e != cudaSuccess)	{throw std::runtime_error(std::string("nvfp4_gpu: ") + cudaGetErrorString(e));}
		}

		//! Encode the property prp (on device) of a vector, for example vd.getPropVector()
		template<unsigned int prp, typename vector_type>
		void encode(vector_type & v, size_t n, gpu::ofp_context_t & gpuContext)
		{
			typedef prp_info<prp,vector_type> info;

			encode_impl(nvfp4_prp_access<prp,info::is_array,decltype(v.toKernel())>{v.toKernel()},n,info::components,false,gpuContext);
		}

		//! Encode a column-major matrix (on device) with inner rows and outer columns
		template<unsigned int prp, typename vector_type>
		void encodeMatrix(vector_type & v, size_t inner, size_t outer, gpu::ofp_context_t & gpuContext)
		{
			if (v.size() < inner*outer)	{throw std::runtime_error("nvfp4_gpu: the vector is smaller than the matrix");}

			encode_impl(nvfp4_dense_access<prp,decltype(v.toKernel())>{v.toKernel(),inner},inner,outer,true,gpuContext);
		}

		//! Decode on the property prp of a vector (on device)
		template<unsigned int prp, typename vector_type>
		void decode(vector_type & v) const
		{
			typedef prp_info<prp,vector_type> info;

			if (v.size() < n_inner || info::components != n_outer)
			{throw std::runtime_error("nvfp4_gpu: the destination does not match the encoded property");}

			auto ite = iterator(n_inner*n_outer);
			nvfp4_prp_access<prp,info::is_array,decltype(v.toKernel())> dst{v.toKernel()};

			CUDA_LAUNCH(nvfp4_decode,ite,toKernel(),dst);
		}

		//! Decode on a column-major matrix (on device), the vector is resized
		template<unsigned int prp, typename vector_type>
		void decodeMatrix(vector_type & v) const
		{
			v.resize(n_inner*n_outer);

			auto ite = iterator(n_inner*n_outer);
			nvfp4_dense_access<prp,decltype(v.toKernel())> dst{v.toKernel(),n_inner};

			CUDA_LAUNCH(nvfp4_decode,ite,toKernel(),dst);
		}

		size_t inner() const {return n_inner;}
		size_t outer() const {return n_outer;}

		//! inner with the padding
		size_t leadingDimension() const {return ld;}

		//! true if the scales have the layout of cuBLASLt
		bool isMatrix() const {return tiled;}

		//! scale of the full container
		float tensorScale() const {return t_scale;}

		//! memory used on the device
		size_t bytesOnDevice() const {return data.size() + scale.size();}

		void * getData() const {return const_cast<bytes &>(data).template getDeviceBuffer<0>();}
		void * getScales() const {return const_cast<bytes &>(scale).template getDeviceBuffer<0>();}

		nvfp4_gpu_ker toKernel() const
		{
			return nvfp4_gpu_ker((unsigned char *)getData(),(unsigned char *)getScales(),n_inner,n_outer,ld,t_scale,tiled);
		}
	};
}

#endif

#endif /* NVFP4_GPU_HPP_ */
