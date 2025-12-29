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
	if(!m_radixScratch.m_keysOut) {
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

void GPUoctree::runTest() {
	int count = 8;
	float *gpu_arr = (float*)Cuda::unifiedMalloc(sizeof(float) * count);
	float *gpu_out = (float*)Cuda::unifiedMalloc(sizeof(float) * count);
	for (int i = 0; i < count; i++) { gpu_arr[i] = -20; }
	gpu_arr[2] = 935;
	gpu_arr[4] = -115;
	int block_count = 1;
	calculateMinMax<<<block_count, count>>>(
		gpu_arr,
		gpu_out,
		count
	);
	cudaDeviceSynchronize();
	std::cout << gpu_out[0] << "\n" << gpu_out[1] << "\n";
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

/*RADIX SORT*/
__global__ void bitMask(
	uint32_t *p_keys,
	unsigned int *p_bitMask,
	unsigned int p_particleCount,
	unsigned int p_bitStart,
	unsigned int p_bitStride
) {
	unsigned int idx = ( unsigned int)(blockDim.x * blockIdx.x + threadIdx.x);
	if(idx >= p_particleCount) { return; }
	p_bitMask[idx] = (unsigned int)(!((p_keys[idx] >> p_bitId) & 1u)); //same as p_bitMask == 0 ? 1 : 0;
}

__global__ void upSweep( //simple tree reduction partial sum using values of p_isZero inplace
	unsigned int *p_isZero,
	unsigned int p_stride,
	unsigned int p_particleCount
) {
	unsigned int idx = ( unsigned int)(blockDim.x * blockIdx.x + threadIdx.x);

	unsigned int rhs = ((idx + 1u) * (2u * p_stride)) - 1u;
	if(rhs >= p_particleCount) { return; }
	unsigned int lhs = rhs - p_stride;
	p_isZero[rhs] += p_isZero[lhs];
}

__global__ void resetRoot(
	unsigned int *p_isZero,
	unsigned int p_particleCount
) {
	if(blockIdx.x == 0 && threadIdx.x == 0) { p_isZero[p_particleCount - 1] = 0; }
}

__global__ void downSweep( //collates tree fragments to get a full "how many zeros up to but not including i"
	unsigned int *p_isZero,
	unsigned int p_stride,
	unsigned int p_particleCount
) {
	unsigned int idx = ( unsigned int)(blockDim.x * blockIdx.x + threadIdx.x);
	unsigned int rhs = ((idx + 1u) * (2u * p_stride)) - 1u;
	if(rhs >= p_particleCount) { return; }
	unsigned int lhs = rhs - p_stride;
	unsigned int temp_lhs_value = p_isZero[lhs];
	p_isZero[lhs] = p_isZero[rhs]; //lhs inherits parent
	p_isZero[rhs] += temp_lhs_value; //this appends basically the half of the tree before the rhs so all the rhs are now collated sums of them selves and the entire former half of the tree
}

__global__ void mapKeys(
	uint32_t *p_keysIn, uint32_t *p_keysOut,
	unsigned int *p_particleIndexIn, unsigned int *p_particleIndexOut,
	unsigned int *p_isZero,
	unsigned int *p_zeroSum,
	unsigned int p_particleCount,
	unsigned int *p_errorFlag
) {
	unsigned int idx = (unsigned int)(blockDim.x * blockIdx.x + threadIdx.x);
	if(idx >= p_particleCount) { return; }
	
	unsigned int zero_count = p_zeroSum[p_particleCount - 1] + p_isZero[p_particleCount - 1];
	unsigned int new_index = 0;
	
	if(p_isZero[idx]) { new_index = p_zeroSum[idx]; }
	else { new_index = zero_count + (idx - p_zeroSum[idx]); }
	if(new_index >= p_particleCount) {
		//atomicExch(p_errorFlag, 1u);
		*p_errorFlag = new_index;
		return; 
	}

	p_keysOut[new_index] = p_keysIn[idx];
	p_particleIndexOut[new_index] = p_particleIndexIn[idx];
}



void GPUoctree::radixSort(
	uint32_t *&p_keys,
	unsigned int *&p_particleIndices,
	unsigned int p_axisBitCount,
	unsigned int p_bitStride, //how many bits we sort per radix iteration
	unsigned int p_particleCount,
	radixScratch p_radixScratch
) {
	unsigned int thread_count = 256;
	unsigned int block_count = (p_particleCount + thread_count - 1) / thread_count;
	unsigned int bit_count = 3 * p_axisBitCount; //how many bits per key
	
	uint32_t *keys_in = p_keys;
	uint32_t *keys_out = p_radixScratch.m_keysOut;
	
	unsigned int *particle_indices_in = p_particleIndices;
	unsigned int *particle_indices_out = p_radixScratch.m_particleIndicesOut;
	
	unsigned int *is_zero = p_radixScratch.m_isZero;
	unsigned int *zero_sum = p_radixScratch.m_zeroSum;

	unsigned int *error_flag = p_radixScratch.m_errorFlag;

	for(unsigned int bit_id = 0; bit_id < bit_count; bit_id += p_bitStride) {
		std::cout << "Radix Sort Bit: " << bit_id << "\n";
		scopeTimer bitSortTimer("Bit Sort", std::clog);
		{ //bit masking
			scopeTimer bitMaskTimer("Bit Masking", std::clog);
			bitMask<<<block_count, thread_count>>>(
				keys_in,
				is_zero,
				p_particleCount,
				bit_id
			); //here we have the mask of whether bit bit_id of the each morton key == 0
			cudaDeviceSynchronize();
			Cuda::memcpy(
				zero_sum,
				is_zero,
				p_particleCount * sizeof(unsigned int)
			); //zero_sum will be altered in place
		}
		
		unsigned int stride_end = 1;
		{ //upsweep
			scopeTimer upsweepTimer("Up Sweep", std::clog);
			for(unsigned int stride = 1; stride < p_particleCount; stride <<= 1) {
				unsigned int pair_count = p_particleCount / (2 * stride);
				unsigned int upsweep_block_count = (pair_count + thread_count - 1) / thread_count;;
				upSweep<<<upsweep_block_count, thread_count>>>(
					zero_sum,
					stride,
					p_particleCount
				);
				cudaDeviceSynchronize();
				stride_end = stride;
			}
		}

		{ //reset root node to 0
			scopeTimer rootResetTimer("Reset Root", std::clog);
			resetRoot<<<1, 1>>>(
				zero_sum,
				p_particleCount
			);
			cudaDeviceSynchronize();
		}

		{ //down sweep
			scopeTimer downSweepTimer("Down Sweep", std::clog);
			for(unsigned int stride = stride_end; stride >= 1; stride >>= 1) {
				unsigned int pair_count = p_particleCount / (2 * stride);
				unsigned int downsweep_block_count = (pair_count + thread_count - 1) / thread_count;;
				downSweep<<<downsweep_block_count, thread_count>>>(
					zero_sum,
					stride,
					p_particleCount
				);
				cudaDeviceSynchronize();
				if(stride == 1) { break; }
			}
		}

		if(0)
		{ //validate prefix scan
			unsigned int *h_is_zero  = new unsigned int[p_particleCount];
			unsigned int *h_zero_sum = new unsigned int[p_particleCount];

			cudaMemcpy(
				h_is_zero,
				is_zero,
				p_particleCount * sizeof(unsigned int),
				cudaMemcpyDeviceToHost
			);

			cudaMemcpy(
				h_zero_sum,
				zero_sum,
				p_particleCount * sizeof(unsigned int),
				cudaMemcpyDeviceToHost
			);

			unsigned int running = 0;
			bool ok = true;

			for(unsigned int i = 0; i < p_particleCount; i++) {

				//exclusive prefix sum check
				if(h_zero_sum[i] != running) {
					std::cout
						<< "SCAN ERROR at i=" << i
						<< " expected=" << running
						<< " got=" << h_zero_sum[i]
						<< "\n";
					ok = false;
					break;
				}

				//bounds check
				if(h_zero_sum[i] > i) {
					std::cout
						<< "SCAN ERROR (bounds) at i=" << i
						<< " zero_sum=" << h_zero_sum[i]
						<< "\n";
					ok = false;
					break;
				}

				running += h_is_zero[i];
			}

			unsigned int zero_count =
				h_zero_sum[p_particleCount - 1] + h_is_zero[p_particleCount - 1];

			if(ok) {
				std::cout
					<< "PREFIX SCAN OK — zero_count = "
					<< zero_count
					<< "\n";
			} else {
				std::cout << "PREFIX SCAN INVALID\n";
			}

			delete[] h_is_zero;
			delete[] h_zero_sum;
		}

		{ //key mapping to new positions
			scopeTimer mappingTimer("Key Mapping", std::clog);
			cudaMemset(error_flag, 0, sizeof(unsigned int));
			mapKeys<<<block_count, thread_count>>>(
				keys_in, keys_out,
				particle_indices_in, particle_indices_out,
				is_zero,
				zero_sum,
				p_particleCount,
				error_flag
			);
			cudaDeviceSynchronize();

			unsigned int host_error_flag = 0;
			cudaMemcpy(
				&host_error_flag,
				error_flag,
				sizeof(unsigned int),
				cudaMemcpyDeviceToHost
			);
			if(host_error_flag) {
				std::cout << "ERROR: mapKeys<<<>>>() " << host_error_flag << "\n";
				break;
			}
			
			uint32_t *temp_key = keys_in;
			keys_in = keys_out;
			keys_out = temp_key;
	
			unsigned int *temp_indices = particle_indices_in;
			particle_indices_in = particle_indices_out;
			particle_indices_out = temp_indices;
		}
	}
	p_keys = keys_in;
	p_particleIndices = particle_indices_in;
}

void GPUoctree::build(universe const &p_universe, unsigned int p_axisBitCount) {
	m_axisBitCount = p_axisBitCount;
	unsigned int particle_count = p_universe.m_particles->m_particleCount;
	if((particle_count & (particle_count - 1)) != 0) {
		std::cout << "NOT POWER OF TWO\n";
	}
	
	for(int arr_id = 0; arr_id < 4; arr_id++) {
		if(!m_positionCopies[arr_id]) { m_positionCopies[arr_id] = (float*)Cuda::malloc(sizeof(float) * particle_count); } //arr of floats for each axis
	}
	if(!m_keyBuffer) { m_keyBuffer = (uint32_t*)Cuda::malloc(particle_count * sizeof(uint32_t)); }
	if(!m_particleIndices) { m_particleIndices = (unsigned int*)Cuda::malloc(particle_count * sizeof(unsigned int)); }
	if(!m_radixScratch.m_keysOut) { //malloc the radix scratch container and the buffers on the gpu
		m_radixScratch.m_keysOut = (uint32_t*)Cuda::malloc(particle_count * sizeof(uint32_t));
		m_radixScratch.m_particleIndicesOut = (unsigned int*)Cuda::malloc(particle_count * sizeof(unsigned int));
		m_radixScratch.m_isZero = (unsigned int*)Cuda::malloc(particle_count * sizeof(unsigned int));
		m_radixScratch.m_zeroSum = (unsigned int*)Cuda::malloc(particle_count * sizeof(unsigned int));
		m_radixScratch.m_errorFlag = (unsigned int*)Cuda::malloc(sizeof(unsigned int));
	}

	{
		cudaDeviceSynchronize();
		scopeTimer AABBTimer("AABB Calculation", std::clog);
		AABB(p_universe);
		cudaDeviceSynchronize();
	}

	unsigned int thread_count = 256;
	unsigned int block_count = (particle_count + thread_count - 1) / thread_count; //giving it will be an integer divide, how many lots of threads fits into the particle count

	{
		scopeTimer mortonTimer("Create Morton Key Pairs", std::clog);
		createMortonKeyPairs<<<block_count, thread_count>>>(
			p_universe.m_particles,
			m_min,
			m_max,
			p_axisBitCount,
			m_keyBuffer,
			m_particleIndices
		);
		cudaDeviceSynchronize();
	}
	
	{
		scopeTimer radixTimer("Radix Sort", std::clog);
		radixSort(
			m_keyBuffer,
			m_particleIndices,
			p_axisBitCount,
			particle_count,
			m_radixScratch
		);
		cudaDeviceSynchronize();
	}

}