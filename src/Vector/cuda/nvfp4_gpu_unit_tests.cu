#include "config.h"
#define BOOST_TEST_DYN_LINK
#include <boost/test/unit_test.hpp>
#include <random>
#include "Vector/cuda/nvfp4_gpu.hpp"

#ifdef OPENFPM_HAVE_NVFP4

// read the compressed values in a kernel
template<typename vector_out>
__global__ void nvfp4_sum_components(openfpm::nvfp4_gpu_ker<> v, vector_out out)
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
	typedef openfpm::nvfp4_tiled tiled;
	typedef openfpm::nvfp4_compact compact;
	const size_t ld = 256;

	// values from the cuBLAS manual: 128 x 4 tiles, offset = (outer % 32) * 16 + (outer / 32) * 4 + inner
	BOOST_REQUIRE_EQUAL(tiled::offset(0,0,ld),0);
	BOOST_REQUIRE_EQUAL(tiled::offset(15,0,ld),0);
	BOOST_REQUIRE_EQUAL(tiled::offset(16,0,ld),1);
	BOOST_REQUIRE_EQUAL(tiled::offset(0,1,ld),16);
	BOOST_REQUIRE_EQUAL(tiled::offset(0,32,ld),4);
	BOOST_REQUIRE_EQUAL(tiled::offset(63,127,ld),31*16 + 3*4 + 3);

	// next tile along inner, and along outer (16 scales per row)
	BOOST_REQUIRE_EQUAL(tiled::offset(64,0,ld),512);
	BOOST_REQUIRE_EQUAL(tiled::offset(0,128,ld),16*128);

	BOOST_REQUIRE_EQUAL(compact::offset(31,2,ld),1 + 2*16);
	BOOST_REQUIRE_EQUAL(compact::size(ld,300),300*16);

	// every block has its own scale
	std::vector<int> used(tiled::size(ld,300),0);
	BOOST_REQUIRE_EQUAL(used.size(),3*128*16);
	for (size_t j = 0 ; j < 300 ; j++)
	{
		for (size_t i = 0 ; i < 256 ; i += 16)	{used.at(tiled::offset(i,j,ld))++;}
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
	const size_t n = 6240;

	openfpm::vector_gpu<aggregate<float>> v, r;
	v.resize(n);
	r.resize(n);
	for (size_t i = 0 ; i < n ; i++)	{v.template get<0>(i) = ((i % 16) < 8)?val[i % 8]:-val[i % 8];}
	v.template hostToDevice<0>();

	openfpm::nvfp4_gpu c;
	c.encode<0>(v,n,gpuContext);
	c.decode<0>(r);
	r.template deviceToHost<0>();

	for (size_t i = 0 ; i < n ; i++)
	{BOOST_REQUIRE_SMALL(r.template get<0>(i) - v.template get<0>(i),1e-5f);}

	// all zero
	v.template fill<0>(0);
	v.template hostToDevice<0>();
	c.encode<0>(v,n,gpuContext);
	c.decode<0>(r);
	r.template deviceToHost<0>();
	for (size_t i = 0 ; i < n ; i++)	{BOOST_REQUIRE_EQUAL(r.template get<0>(i),0.0f);}

	// not a number, and a destination that does not match
	v.template get<0>(77) = std::numeric_limits<float>::quiet_NaN();
	v.template hostToDevice<0>();
	BOOST_REQUIRE_THROW(c.encode<0>(v,n,gpuContext),std::runtime_error);

	openfpm::vector_gpu<aggregate<float>> small;
	small.resize(n-1);
	BOOST_REQUIRE_THROW(c.decode<0>(small),std::runtime_error);
}

BOOST_AUTO_TEST_SUITE_END()

#endif
