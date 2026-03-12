#include <curand_kernel.h>
#include "graphics/Cuda.hpp"
#include "simulation/octree.hpp"




GPUoctree::GPUoctree() :
	m_keyBuffer(nullptr),
	m_particleIndices(nullptr)
{
	for(int arr_id = 0; arr_id < 4; arr_id++) {
		m_positionCopies[arr_id] = nullptr; //clear to allow for different universe sises per build (disable for now since i dont wanna clear and re malloc each frame)
	}
	m_radixScratch.m_keysOut = nullptr;
}

GPUoctree::~GPUoctree() {
	Cuda::free(m_keyBuffer);
	for(int arr_id = 0; arr_id < 4; arr_id++) {
		Cuda::free(m_positionCopies[arr_id]); //arr of floats for each axis
	}
	if(m_radixScratch.m_keysOut) {
		Cuda::free(m_radixScratch.m_keysOut);
		Cuda::free(m_radixScratch.m_particleIndicesOut);
		Cuda::free(m_radixScratch.m_isZero);
		Cuda::free(m_radixScratch.m_zeroSum);
		Cuda::free(m_radixScratch.m_errorFlag);
	}
}

__global__ void calculateMinMax(
	float *p_values,
	float *p_out,
	int p_count
) {
	int start_index = blockDim.x * blockIdx.x;
	int block_size = min(blockDim.x, p_count - start_index);
	int thread_id = threadIdx.x;

	for (int stride = 1; stride < block_size; stride <<= 1) {
		unsigned int local_base = thread_id * 2 * stride;

		if (local_base + stride < block_size) {
			int min_lhs = start_index + local_base;
			int max_lhs = min_lhs + (stride - 1);
			int min_rhs = min_lhs + stride;
			int max_rhs = max_lhs + stride;


			float min_val = fminf(p_values[min_lhs], p_values[min_rhs]);
			float max_val = fmaxf(p_values[max_lhs], p_values[max_rhs]);

			p_values[min_lhs] = min_val;
			p_values[max_rhs] = max_val;
		}

		__syncthreads(); //MUST be unconditional else not all threads will sync
	}

	//write packed min/max for this block
	int out_index = blockIdx.x * 2;
	p_out[out_index] = p_values[start_index];

	if (block_size > 1) {
		p_out[out_index + 1] = p_values[start_index + block_size - 1];
	}
}

void GPUoctree::AABB(
	universe const &p_universe
) {
	int particle_count = p_universe.m_particles->m_particleCount;
	size_t arr_byte_size = sizeof(float) * particle_count;
	Cuda::memcpy(
		m_positionCopies[0],
		p_universe.m_particles->m_posX,
		arr_byte_size
	);
	Cuda::memcpy(
		m_positionCopies[1],
		p_universe.m_particles->m_posY,
		arr_byte_size
	);
	Cuda::memcpy(
		m_positionCopies[2],
		p_universe.m_particles->m_posZ,
		arr_byte_size
	);

	int thread_count = 256;
	
	for(int dimension = 0; dimension < 3; dimension++) {
		float *in = m_positionCopies[dimension];
		float *out = m_positionCopies[3];
		int array_size = particle_count;
		while(array_size > 2) {
			int block_count = (array_size + (thread_count-1)) / thread_count;
			calculateMinMax<<<block_count, thread_count>>>(in, out, array_size);
			cudaDeviceSynchronize();
			float *temp = in;
			in = out;
			out = temp;
			array_size = block_count * 2; //each block produces a minmax pair
		}
		float min_max_pair[2];
		cudaMemcpy(min_max_pair, in, 2 * sizeof(float), cudaMemcpyDeviceToHost); //since the swap happens always at the end of the loop, in contains the out data
		m_min[dimension] = min_max_pair[0]; 
		m_max[dimension] = min_max_pair[1];
	}
}

__global__ void createMortonKeyPairs(
	particles *p_particles,
	vec3f p_minPosition,
	vec3f p_maxPosition,
	unsigned int p_axisResolution,
	uint32_t *p_keyBuffer,
	unsigned int *p_particleIndices
) {
	int pid = blockDim.x * blockIdx.x + threadIdx.x; //how wide is the block * how many blocks over am i + the thread i am in the block
	if(pid >= p_particles->m_particleCount) { return; }
	
	//linear particle ids
	p_particleIndices[pid] = pid;

	//morton key creation
	//scale positions
	vec3f universe_extent = p_maxPosition - p_minPosition;
	for(int dimension_id = 0; dimension_id < 3; dimension_id++) {
		universe_extent[dimension_id] = universe_extent[dimension_id] > 0.0f ? (1.0f / universe_extent[dimension_id]) : 0.0f;
	}
	uint32_t scale = 1u << p_axisResolution; //10 bit length produces 1024 say
	float x_float = (p_particles->m_posX[pid] - p_minPosition.x) * universe_extent.x; //we now have the x pos as a % of how far across the universe on the x axis so 0.5 would mean it sits in teh middle of the universe on the x axis
	x_float = fminf(fmaxf(x_float, 0.0f), 1.0f); //first ensure its >= 0 then make sure its <= 1
	uint32_t x_integer = min(
		static_cast<uint32_t>(
			x_float * scale
		),
		scale - 1
	); //ensure floating point inprecision hasnt allowed us to exceed the scale. if the x_float was 1.0001 then x_i would be > 2^bitLength being in the bitLength+1th bit

	float y_float = (p_particles->m_posY[pid] - p_minPosition.y) * universe_extent.y;
	y_float = fminf(fmaxf(y_float, 0.0f), 1.0f);
	uint32_t y_integer = min(
		static_cast<uint32_t>(
			y_float * scale
		),
		scale - 1
	);

	float z_float = (p_particles->m_posZ[pid] - p_minPosition.z) * universe_extent.z;
	z_float = fminf(fmaxf(z_float, 0.0f), 1.0f);
	uint32_t z_integer = min(
		static_cast<uint32_t>(
			z_float * scale
		),
		scale - 1
	);

	//fragment xyz positions to go from largest value to smallest in triplets to build our octree traversal structure
	uint32_t morton = 0; //fresh block of 32 0s
	for(int bit_id = p_axisResolution-1; bit_id >= 0; --bit_id) {
		//get the bit_idth bit
		morton <<= 3; //the msb of the triplet need to shift up so we can add the now LSB triplet
		morton |= ((x_integer >> bit_id) & 1u) << 2;
		morton |= ((y_integer >> bit_id) & 1u) << 1;
		morton |= ((z_integer >> bit_id) & 1u);
	}
	p_keyBuffer[pid] = morton;
}

//within my block of keys, how many times does value k occur?
__global__ void valueHistogram(
	uint32_t const *p_keys,
	unsigned int *p_bucketHistogram,
	unsigned int p_bitStart,
	unsigned int p_particleCount
) {
	__shared__ unsigned int value_count[16]; //2^4 possible values
	if(threadIdx.x < 16) {
		value_count[threadIdx.x] = 0; //init bucket counts
	}
	__syncthreads();

	unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if(idx < p_particleCount) {
		uint32_t key = p_keys[idx];
		unsigned int bucket = (key >> p_bitStart) & 0x0F;
		atomicAdd(&value_count[bucket], 1);
	}
	__syncthreads();

	if(threadIdx.x < 16) {
		p_bucketHistogram[(blockIdx.x * 16) + threadIdx.x] = value_count[threadIdx.x]; //write back to global memory
	}
}

//up to but not including my block, how many times did value k occur?
__global__ void histogramPrefixScan(
	unsigned int const *p_bucketHistogram, //value occurences per block
	unsigned int *p_bucketCounts //how many value occurence up to this point
) {
	if(threadIdx.x >= 16) { return; }

	unsigned int sum = 0;
	for(unsigned int block_id = 0; block_id < blockIdx.x; block_id++) {
		sum += p_bucketHistogram[(block_id * 16) + threadIdx.x];
	}
	p_bucketCounts[(blockIdx.x * 16) + threadIdx.x] = sum;
}

//over all blocks, how many times did value k occur
__global__ void reduceBucketTotals(
	unsigned int const *p_bucketHistogram,
	unsigned int *p_bucketTotals,
	unsigned int p_blockCount
) {
	if(threadIdx.x >= 16) { return; }
	unsigned int sum = 0;
	for(unsigned int block_id = 0; block_id < p_blockCount ; block_id++) {
		sum += p_bucketHistogram[(block_id * 16) + threadIdx.x];
	}
	p_bucketTotals[threadIdx.x] = sum;
}

//for value k, how many times does value [0, k) occur?
__global__ void bucketOffsets(
	unsigned int const *p_bucketTotals,
	unsigned int *p_bucketStartIndex
) {
	__shared__ unsigned int prefix_sum[16];
	if(threadIdx.x >= 16) { return; }
	
	prefix_sum[threadIdx.x] = p_bucketTotals[threadIdx.x];
	__syncthreads();

	for(unsigned int bucket_offset = 1; bucket_offset < 16; bucket_offset <<= 1) {
		unsigned int value = prefix_sum[threadIdx.x];
		if(threadIdx.x >= bucket_offset) {
			value += prefix_sum[threadIdx.x - bucket_offset];
		}
		__syncthreads();
		prefix_sum[threadIdx.x] = value;
		__syncthreads();
	}

	p_bucketStartIndex[threadIdx.x] = prefix_sum[threadIdx.x] - p_bucketTotals[threadIdx.x];
}

__global__ void radixScatter(
	uint32_t const *p_keysIn, uint32_t *p_keysOut,
	unsigned int const *p_particleIndexIn, unsigned int *p_particleIndexOut,
	unsigned int const *p_bucketCounts, unsigned int const *p_bucketStartIndex,
	unsigned int p_bitStart,
	unsigned int p_particleCount
) {
	__shared__ unsigned int local_bucket_offset[16];
	if(threadIdx.x < 16) {
		local_bucket_offset[threadIdx.x] = 0;
	}
	__syncthreads();
	
	unsigned int idx = blockDim.x * blockIdx.x + threadIdx.x;
	if(idx >= p_particleCount) { return; }

	uint32_t key = p_keysIn[idx];
	unsigned int bucket = (key >> p_bitStart) & 0x0F;
	unsigned int local_offset = atomicAdd(&local_bucket_offset[bucket], 1);

	unsigned int out_index = p_bucketStartIndex[bucket] + p_bucketCounts[(blockIdx.x * 16) + bucket] + local_offset;
	p_keysOut[out_index] = key;
	p_particleIndexOut[out_index] = p_particleIndexIn[idx];
}

void GPUoctree::runTest() {

}


void GPUoctree::build(universe const &p_universe, unsigned int p_axisBitCount) {


}