/*
 * nvfp4_gpu.hpp
 *
 * GPU storage in NVFP4: 4-bit E2M1 values, one unsigned E4M3 scale every 16 values and one float
 * scale for the full container.
 */

#ifndef NVFP4_GPU_HPP_
#define NVFP4_GPU_HPP_

#include "Vector/cuda/gpu_block_access.hpp"

// The FP4 types exist only in CUDA 13 (and with the CUDA backend)
#if defined(OPENFPM_HAVE_GPU_BLOCK_ACCESS) && defined(CUDART_VERSION) && CUDART_VERSION >= 13000

#define OPENFPM_HAVE_NVFP4

#include <cuda_fp4.h>
#include <cuda_fp8.h>

namespace openfpm
{
	//! Number format, for example matrix_gpu<nvfp4>
	struct nvfp4 {};

	//! values that share one scale
	constexpr size_t nvfp4_block = gpu_block;

	//! maximum of the E2M1 and E4M3 formats
	constexpr float nvfp4_max_e2m1 = 6.0f;
	constexpr float nvfp4_max_e4m3 = 448.0f;

	//! Position of the scales: one after the other
	struct nvfp4_compact
	{
		//! number of scales for ld x outer values
		static size_t size(size_t ld, size_t outer)	{return outer * (ld / nvfp4_block);}

		//! position of the scale of the block that contain (i,j)
		__device__ __host__ static size_t offset(size_t i, size_t j, size_t ld)
		{
			return i / nvfp4_block + j * (ld / nvfp4_block);
		}
	};

	//! Position of the scales that cuBLASLt expects for CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3: row-major tiles of
	//! 128 x 4 scales, outer is padded to 128
	struct nvfp4_tiled
	{
		//! number of scales for ld x outer values
		static size_t size(size_t ld, size_t outer)	{return (outer + 127) / 128 * 128 * (ld / nvfp4_block);}

		//! position of the scale of the block that contain (i,j)
		__device__ __host__ static size_t offset(size_t i, size_t j, size_t ld)
		{
			size_t sf = i / nvfp4_block;
			size_t o = j % 128;

			return ((j / 128) * (ld / nvfp4_block) + (sf / 4) * 4) * 128 + (o % 32) * 16 + (o / 32) * 4 + sf % 4;
		}
	};

	/*! \brief Kernel view of the values in NVFP4, it can be read element by element
	 *
	 * \tparam scale_layout position of the scales, nvfp4_compact or nvfp4_tiled
	 *
	 */
	template<typename scale_layout = nvfp4_compact>
	class nvfp4_gpu_ker
	{
		unsigned char * data;
		unsigned char * scale;
		size_t n_inner;
		size_t n_outer;
		size_t ld;
		float t_scale;

	public:

		nvfp4_gpu_ker(unsigned char * data, unsigned char * scale, size_t n_inner, size_t n_outer, size_t ld, float t_scale)
		:data(data),scale(scale),n_inner(n_inner),n_outer(n_outer),ld(ld),t_scale(t_scale)
		{}

		__device__ __host__ size_t inner() const {return n_inner;}
		__device__ __host__ size_t outer() const {return n_outer;}

		//! number of elements, so that it can be used like the other vectors
		__device__ __host__ size_t size() const {return n_inner;}

		//! value i of the component j, without the scale of the container
		__device__ __host__ float getUnscaled(size_t i, size_t j = 0) const
		{
			unsigned char b = data[(i + j*ld) / 2];

			__nv_fp4_e2m1 v;
			v.__x = (i % 2)?(b >> 4):(b & 0xF);

			__nv_fp8_e4m3 s;
			s.__x = scale[scale_layout::offset(i,j,ld)];

			return (float)v * (float)s;
		}

		//! value i of the component j
		__device__ __host__ float get(size_t i, size_t j = 0) const	{return getUnscaled(i,j) * t_scale;}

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
			scale[scale_layout::offset(i,j,ld)] = s.__x;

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

	template<typename src_type, typename dst_type>
	__global__ void nvfp4_encode(src_type src, dst_type dst, size_t n_blk)
	{
		size_t b = threadIdx.x + (size_t)blockIdx.x * blockDim.x;

		if (b >= n_blk * dst.outer())	{return;}

		size_t i = (b % n_blk)*nvfp4_block;
		size_t j = b / n_blk;

		float v[nvfp4_block];
		float max = gpu_read_block(src,i,j,dst.inner(),v);

		dst.setBlock(i,j,v,max);
	}

	template<typename src_type, typename dst_type>
	__global__ void nvfp4_decode(src_type src, dst_type dst)
	{
		size_t e = threadIdx.x + (size_t)blockIdx.x * blockDim.x;

		if (e >= src.inner() * src.outer())	{return;}

		size_t i = e % src.inner();
		size_t j = e / src.inner();

		dst.set(i,j,src.get(i,j));
	}

	/*! \brief inner x outer values in NVFP4 on the GPU, common part of nvfp4_gpu and matrix_gpu<nvfp4>
	 *
	 * Blocks of 16 consecutive values along inner share one scale. The precision is relative to the largest value
	 * of each block: a value smaller than about 1/24 of it become zero.
	 *
	 * \tparam scale_layout position of the scales, nvfp4_compact or nvfp4_tiled
	 * \tparam Memory allocator to use
	 *
	 */
	template<typename scale_layout, typename Memory>
	class nvfp4_base
	{
		typedef openfpm::vector<aggregate<unsigned char>,Memory,memory_traits_inte> bytes;

		bytes data;
		bytes scale;
		gpu_abs_max abs_max;

		size_t n_inner = 0;
		size_t n_outer = 0;
		size_t ld = 0;
		float t_scale = 1.0f;

	protected:

		//! Set the size, all the values are zero
		void resize_impl(size_t inner, size_t outer)
		{
			n_inner = inner;
			n_outer = outer;
			ld = (inner + 63) / 64 * 64;
			t_scale = 1.0f;

			data.resize(ld / 2 * outer);
			scale.resize(scale_layout::size(ld,outer));

			if (data.size() == 0)	{return;}

			// the padding must be zero
			cudaError_t e = cudaMemset(getData(),0,data.size());
			if (e == cudaSuccess)	{e = cudaMemset(getScales(),0,scale.size());}
			if (e != cudaSuccess)	{throw std::runtime_error(std::string("nvfp4: ") + cudaGetErrorString(e));}
		}

		template<typename src_type>
		void encode_impl(src_type src, size_t inner, size_t outer, gpu::ofp_context_t & gpuContext)
		{
			resize_impl(inner,outer);

			if (inner == 0 || outer == 0)	{return;}

			t_scale = abs_max(src,inner,outer,gpuContext) / (nvfp4_max_e2m1 * nvfp4_max_e4m3);

			// everything is (almost) zero
			if (t_scale < std::numeric_limits<float>::min())	{t_scale = 1.0f;}

			size_t n_blk = (n_inner + nvfp4_block - 1) / nvfp4_block;
			auto ite = gpu_linear_iterator(n_blk*n_outer);

			CUDA_LAUNCH(nvfp4_encode,ite,src,view(),n_blk);
		}

		template<typename dst_type>
		void decode_impl(dst_type dst) const
		{
			if (n_inner == 0 || n_outer == 0)	{return;}

			auto ite = gpu_linear_iterator(n_inner*n_outer);

			CUDA_LAUNCH(nvfp4_decode,ite,view(),dst);
		}

		size_t inner_impl() const {return n_inner;}
		size_t outer_impl() const {return n_outer;}

		nvfp4_gpu_ker<scale_layout> view() const
		{
			return nvfp4_gpu_ker<scale_layout>((unsigned char *)getData(),(unsigned char *)getScales(),n_inner,n_outer,ld,t_scale);
		}

	public:

		//! inner with the padding
		size_t leadingDimension() const {return ld;}

		//! scale of the full container
		float tensorScale() const {return t_scale;}

		//! memory used on the device
		size_t bytesOnDevice() const {return data.size() + scale.size();}

		void * getData() const {return const_cast<bytes &>(data).template getDeviceBuffer<0>();}
		void * getScales() const {return const_cast<bytes &>(scale).template getDeviceBuffer<0>();}
	};

	/*! \brief Particle property in NVFP4 on the GPU
	 *
	 * inner is the number of particles, outer the number of components. Neighborhood values should be close in
	 * memory (sorted particles), because 16 consecutive particles share one scale.
	 *
	 * The content is a copy: encode again after the source change, or after map().
	 *
	 * For matrices see matrix_gpu<nvfp4>
	 *
	 */
	class nvfp4_gpu : public nvfp4_base<nvfp4_compact,CudaMemory>
	{
		template<unsigned int prp, typename vector_type>
		struct prp_info
		{
			typedef typename boost::mpl::at<typename vector_type::value_type::type,boost::mpl::int_<prp>>::type type;

			static_assert(std::rank<type>::value <= 1,"NVFP4 supports scalar and one-dimensional array properties");

			static constexpr bool is_array = std::rank<type>::value == 1;
			static constexpr size_t components = is_array?std::extent<type>::value:1;
		};

	public:

		//! Set the size, all the values are zero
		void resize(size_t inner, size_t outer = 1)	{this->resize_impl(inner,outer);}

		//! Encode the property prp (on device) of a vector, for example vd.getPropVector()
		template<unsigned int prp, typename vector_type>
		void encode(vector_type & v, size_t n, gpu::ofp_context_t & gpuContext)
		{
			typedef prp_info<prp,vector_type> info;

			this->encode_impl(gpu_prp_access<prp,info::is_array,decltype(v.toKernel())>{v.toKernel()},n,info::components,gpuContext);
		}

		//! Decode on the property prp of a vector (on device)
		template<unsigned int prp, typename vector_type>
		void decode(vector_type & v) const
		{
			typedef prp_info<prp,vector_type> info;

			if (v.size() < inner() || info::components != outer())
			{throw std::runtime_error("nvfp4_gpu: the destination does not match the encoded property");}

			this->decode_impl(gpu_prp_access<prp,info::is_array,decltype(v.toKernel())>{v.toKernel()});
		}

		size_t inner() const {return this->inner_impl();}
		size_t outer() const {return this->outer_impl();}

		nvfp4_gpu_ker<> toKernel() const	{return this->view();}
	};
}

#endif

#endif /* NVFP4_GPU_HPP_ */
