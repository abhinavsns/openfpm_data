/*
 * gpu_block_access.hpp
 *
 * Read the properties of a GPU vector as inner x outer values, and find the largest one. It is shared by
 * the containers that store them in a format with a scale
 */

#ifndef GPU_BLOCK_ACCESS_HPP_
#define GPU_BLOCK_ACCESS_HPP_

#include "Vector/map_vector.hpp"

#if defined(__NVCC__) && !defined(CUDA_ON_CPU) && !defined(__HIP__)

#define OPENFPM_HAVE_GPU_BLOCK_ACCESS

#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include "util/cuda/reduce_ofp.cuh"

namespace openfpm
{
	//! values read together, in NVFP4 they share one scale
	constexpr size_t gpu_block = 16;

	//! Access a scalar or one-dimensional array property as (element,component)
	template<unsigned int prp, bool is_array, typename vector_ker>
	struct gpu_prp_access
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

	//! Access the scalar property prp as a column-major matrix with ld rows
	template<unsigned int prp, typename vector_ker>
	struct gpu_dense_access
	{
		vector_ker v;
		size_t ld;

		__device__ float get(size_t i, size_t j) const	{return v.template get<prp>(i + j*ld);}
		__device__ void set(size_t i, size_t j, float val)	{v.template get<prp>(i + j*ld) = val;}
	};

	//! Access the first n elements of the property prp of v (on device) as a column-major matrix with ld rows
	template<unsigned int prp, typename vector_type>
	auto make_gpu_dense_access(vector_type & v, size_t ld, size_t n) -> gpu_dense_access<prp,decltype(v.toKernel())>
	{
		if (v.size() < n)	{throw std::runtime_error("The vector is smaller than the matrix");}

		// the kernel vectors use unsigned int as index
		if (n > (size_t)std::numeric_limits<unsigned int>::max())
		{throw std::runtime_error("The matrix is too big to be copied from or to a vector");}

		return gpu_dense_access<prp,decltype(v.toKernel())>{v.toKernel(),ld};
	}

	//! Read a block and return the maximum of the absolute values, infinite if one of them is not finite
	template<typename src_type>
	__device__ inline float gpu_read_block(const src_type & src, size_t i, size_t j, size_t n_inner, float (& v)[gpu_block])
	{
		float max = 0.0f;

		for (size_t k = 0 ; k < gpu_block ; k++)
		{
			v[k] = (i + k < n_inner)?src.get(i+k,j):0.0f;

			// the maximum ignore NaN
			max = fmaxf(max,isfinite(v[k])?fabsf(v[k]):INFINITY);
		}

		return max;
	}

	template<typename src_type, typename max_type>
	__global__ void gpu_block_max(src_type src, max_type max, size_t n_inner, size_t n_blk)
	{
		size_t b = threadIdx.x + (size_t)blockIdx.x * blockDim.x;

		if (b >= max.size())	{return;}

		float v[gpu_block];
		max.template get<0>(b) = gpu_read_block(src,(b % n_blk)*gpu_block,b / n_blk,n_inner,v);
	}

	//! One thread for each of the n elements
	inline ite_gpu<1> gpu_linear_iterator(size_t n)
	{
		constexpr size_t thr = 256;

		if (n > (size_t)std::numeric_limits<int>::max())
		{throw std::runtime_error("gpu_linear_iterator: too many elements for one kernel launch");}

		ite_gpu<1> ite;
		ite.thr = dim3(thr);
		ite.wthr = dim3((n + thr - 1) / thr);
		return ite;
	}

	//! Maximum of the absolute values, it keeps the buffers for the next call
	class gpu_abs_max
	{
		openfpm::vector_gpu<aggregate<float>> blk_max;
		CudaMemory red;

	public:

		gpu_abs_max() {}

		// the buffers are temporary, there is nothing to copy
		gpu_abs_max(const gpu_abs_max &) {}
		gpu_abs_max & operator=(const gpu_abs_max &)	{return *this;}

		template<typename src_type>
		float operator()(src_type src, size_t n_inner, size_t n_outer, gpu::ofp_context_t & gpuContext)
		{
			size_t n_blk = (n_inner + gpu_block - 1) / gpu_block;

			blk_max.resize(n_blk*n_outer);
			if (blk_max.size() == 0)	{return 0.0f;}

			auto ite = gpu_linear_iterator(blk_max.size());
			CUDA_LAUNCH(gpu_block_max,ite,src,blk_max.toKernel(),n_inner,n_blk);

			red.allocate(sizeof(float));
			openfpm::reduce((float *)blk_max.template getDeviceBuffer<0>(),blk_max.size(),(float *)red.getDevicePointer(),
			                gpu::maximum_t<float>(),gpuContext);
			red.deviceToHost();

			float max = *(float *)red.getPointer();

			if (!std::isfinite(max))
			{throw std::runtime_error("The values to encode are not finite");}

			return max;
		}
	};
}

#endif

#endif /* GPU_BLOCK_ACCESS_HPP_ */
