#include "config.h"
#define BOOST_TEST_DYN_LINK
#include <boost/test/unit_test.hpp>
#include <random>
#include "Vector/cuda/nvfp4_gpu.hpp"

#ifdef OPENFPM_HAVE_NVFP4

// read the compressed values in a kernel
template<typename vector_out>
__global__ void nvfp4_sum_components(openfpm::nvfp4_gpu_ker v, vector_out out)
{
	int p = threadIdx.x + blockIdx.x * blockDim.x;

	if (p >= out.size())	{return;}

	float s = 0.0f;
	for (size_t j = 0 ; j < v.outer() ; j++)	{s += v.get(p,j);}

	out.template get<0>(p) = s;
}

BOOST_AUTO_TEST_SUITE( nvfp4_gpu_tests )

BOOST_AUTO_TEST_CASE( nvfp4_scale_layout )
{
	// values from the cuBLAS manual: 128 x 4 tiles, offset = (outer % 32) * 16 + (outer / 32) * 4 + inner
	openfpm::nvfp4_gpu_ker k(nullptr,nullptr,256,300,256,1.0f,true);

	BOOST_REQUIRE_EQUAL(k.scaleOffset(0,0),0);
	BOOST_REQUIRE_EQUAL(k.scaleOffset(15,0),0);
	BOOST_REQUIRE_EQUAL(k.scaleOffset(16,0),1);
	BOOST_REQUIRE_EQUAL(k.scaleOffset(0,1),16);
	BOOST_REQUIRE_EQUAL(k.scaleOffset(0,32),4);
	BOOST_REQUIRE_EQUAL(k.scaleOffset(63,127),31*16 + 3*4 + 3);

	// next tile along inner, and along outer (16 scales per row)
	BOOST_REQUIRE_EQUAL(k.scaleOffset(64,0),512);
	BOOST_REQUIRE_EQUAL(k.scaleOffset(0,128),16*128);

	// every block has its own scale
	std::vector<int> used(3*128*16,0);
	for (size_t j = 0 ; j < 300 ; j++)
	{
		for (size_t i = 0 ; i < 256 ; i += 16)	{used.at(k.scaleOffset(i,j))++;}
	}
	BOOST_REQUIRE_EQUAL(*std::max_element(used.begin(),used.end()),1);
}

BOOST_AUTO_TEST_CASE( nvfp4_encode_decode_property )
{
	gpu::ofp_context_t gpuContext;

	// not a multiple of the block
	const size_t n = 10007;
	openfpm::vector_gpu<aggregate<float,float[3]>> v;
	openfpm::vector_gpu<aggregate<float,float[3]>> r;
	openfpm::vector_gpu<aggregate<float>> sum;
	v.resize(n);
	r.resize(n);
	sum.resize(n);

	std::mt19937 gen(1);
	std::uniform_real_distribution<float> dis(-1.0f,1.0f);

	for (size_t i = 0 ; i < n ; i++)
	{
		// the magnitude change along the vector
		float mag = std::pow(10.0f,-2.0f*i/n);
		v.template get<0>(i) = 1e-6f*mag*dis(gen);
		for (int k = 0 ; k < 3 ; k++)	{v.template get<1>(i)[k] = 1e6f*mag*dis(gen);}
	}
	v.template hostToDevice<0,1>();

	openfpm::nvfp4_gpu c0, c1;
	c0.encode<0>(v,n,gpuContext);
	c1.encode<1>(v,n,gpuContext);

	BOOST_REQUIRE_EQUAL(c1.inner(),n);
	BOOST_REQUIRE_EQUAL(c1.outer(),3);

	// 4 bits per value and 1 byte every 16, inner is padded to 64
	BOOST_REQUIRE_EQUAL(c0.bytesOnDevice(),10048/2 + 10048/16);
	BOOST_REQUIRE_EQUAL(c1.bytesOnDevice(),3*(10048/2 + 10048/16));

	c0.decode<0>(r);
	c1.decode<1>(r);
	r.template deviceToHost<0,1>();

	auto ite = sum.getGPUIterator();
	CUDA_LAUNCH(nvfp4_sum_components,ite,c1.toKernel(),sum.toKernel());
	sum.template deviceToHost<0>();

	for (size_t b = 0 ; b < n ; b += 16)
	{
		float max[4] = {0,0,0,0};
		size_t end = std::min(b+16,n);

		for (size_t i = b ; i < end ; i++)
		{
			max[3] = std::max(max[3],std::fabs(v.template get<0>(i)));
			for (int k = 0 ; k < 3 ; k++)	{max[k] = std::max(max[k],std::fabs(v.template get<1>(i)[k]));}
		}

		// largest step of E2M1 is 2 on 6 (error 1/6), plus the rounding of the scale (1/16)
		const float tol = 1.0f/6.0f + 1.0f/16.0f;

		for (size_t i = b ; i < end ; i++)
		{
			BOOST_REQUIRE_SMALL(r.template get<0>(i) - v.template get<0>(i),max[3]*tol);

			float s = 0.0f;
			for (int k = 0 ; k < 3 ; k++)
			{
				BOOST_REQUIRE_SMALL(r.template get<1>(i)[k] - v.template get<1>(i)[k],max[k]*tol);
				s += r.template get<1>(i)[k];
			}
			BOOST_REQUIRE_CLOSE_FRACTION(1e7f + sum.template get<0>(i),1e7f + s,1e-5);
		}
	}
}

BOOST_AUTO_TEST_CASE( nvfp4_exact_values )
{
	gpu::ofp_context_t gpuContext;

	// all the values of E2M1, they must survive without error
	const float val[8] = {0.0f,0.5f,1.0f,1.5f,2.0f,3.0f,4.0f,6.0f};
	const size_t inner = 48, outer = 130;

	openfpm::vector_gpu<aggregate<float>> v, r;
	v.resize(inner*outer);
	for (size_t i = 0 ; i < v.size() ; i++)
	{
		size_t e = i % inner;
		v.template get<0>(i) = ((e % 16) < 8)?val[e % 8]:-val[e % 8];
		// the last column is zero
		if (i / inner == outer - 1)	{v.template get<0>(i) = 0.0f;}
	}
	v.template hostToDevice<0>();

	openfpm::nvfp4_gpu c;
	c.encodeMatrix<0>(v,inner,outer,gpuContext);
	c.decodeMatrix<0>(r);
	r.template deviceToHost<0>();

	for (size_t i = 0 ; i < v.size() ; i++)
	{BOOST_REQUIRE_SMALL(r.template get<0>(i) - v.template get<0>(i),1e-5f);}

	// all zero
	v.template fill<0>(0);
	v.template hostToDevice<0>();
	c.encodeMatrix<0>(v,inner,outer,gpuContext);
	c.decodeMatrix<0>(r);
	r.template deviceToHost<0>();
	for (size_t i = 0 ; i < v.size() ; i++)	{BOOST_REQUIRE_EQUAL(r.template get<0>(i),0.0f);}
}

BOOST_AUTO_TEST_SUITE_END()

#endif
