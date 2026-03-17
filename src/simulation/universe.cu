#include <curand_kernel.h>

#include "math/vec.hpp"
#include "graphics/Cuda.hpp"
#include "simulation/particle.hpp"
#include "simulation/universe.hpp"
#include "simulation/octree.hpp"

__global__ void initUniverse(
	particles *p_particles,
	float p_radius
) {
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= p_particles->m_particleCount) return;

	curandState rng;
	curand_init(935, idx, 0, &rng);

	//asbtractly: imagine this as we uniformly sample (-1, 1] on the z axis
	//then since on a sphere the xy plane normal to the z axis radius shrinks, we are randomly grabbing z
	//then getting a sample on the xy plane whose radius is scaled correctly to that z value ring
	float u = curand_uniform(&rng) * 2.0f - 1.0f; //random float (-1, 1] | our vertical position
	float phi = curand_uniform(&rng) * 6.283185f; //random float (0, 2pi] | our random rotation
	float sqrt_term = sqrtf(1.0f - (u * u)); //radius 1 north semi circle, so range[0, 1] domain[-1, 1]
	//our circle radius scaling by following the semi circle value which derivative is equal to the radius of the xy discs as u go from the bottom to top of a sphere

	vec3f dir( //random point in unit cube
		sqrt_term * cosf(phi),
		sqrt_term * sinf(phi),
		u
	);
	//dir *= p_radius; //if we did this, radius would be uniformly distributed BUT the density would not as the volume per radius grows so density shrinks as we approach the radius

	//instead we wanna map our linearly random radius to the derivative of the volume of a sphere with respect to radius such that more points are at larger volumes to ensure equal density
	//v(r) = 4/3 * pi * r^3
	//image the CDF asking for a value r (radius) what portion of points are < r
	//then since volume grows with the cube of radius
	//so the CDF grows linearly with the limit r[0, 1]. so we wanna adjust the CDF such that the limit r[0, 1] grows with the cube
	//this way we have more points as we grow with r (this grows with the cube to match the volume)

	//so if we have CDF(r) = u (our linear version where for a radius r, portion of points < r grows linearly)
	//now we wanna sub where CDF(r) = r^3, so point portion grows cubed
	//so we now sub u for r^3 | u = r^3 (to change the mapping)
	//solve for r | cube_root(u) = r
	float inverse_cubed_distribution_radius = cbrtf(curand_uniform(&rng)) * p_radius; //cube root of u scaled to radius | implictly getting the deriviative of the volume with radius since cdf is area under graph which is then the volume function


	p_particles->m_accX[idx] = 0;
	p_particles->m_accY[idx] = 0;
	p_particles->m_accZ[idx] = 0;

	p_particles->m_velX[idx] = 0;
	p_particles->m_velY[idx] = 0;
	p_particles->m_velZ[idx] = 0;

	p_particles->m_posX[idx] = dir.x * inverse_cubed_distribution_radius;
	p_particles->m_posY[idx] = dir.y * inverse_cubed_distribution_radius;
	p_particles->m_posZ[idx] = dir.z * inverse_cubed_distribution_radius;

	p_particles->m_mass[idx] = 0.01;
}

universe::universe(
	size_t p_particleCount,
	unsigned int p_frequency,
	float p_radius
) { //struct of arrays init
	m_frequency = p_frequency;
	m_particles = new particles; //the soa container
	m_particles->m_particleCount = p_particleCount;

	m_particles->m_accX = (float*)Cuda::unifiedMalloc(p_particleCount * sizeof(float));
	m_particles->m_accY = (float*)Cuda::unifiedMalloc(p_particleCount * sizeof(float)); 
	m_particles->m_accZ = (float*)Cuda::unifiedMalloc(p_particleCount * sizeof(float));
	m_particles->m_velX = (float*)Cuda::unifiedMalloc(p_particleCount * sizeof(float));
	m_particles->m_velY = (float*)Cuda::unifiedMalloc(p_particleCount * sizeof(float));
	m_particles->m_velZ = (float*)Cuda::unifiedMalloc(p_particleCount * sizeof(float));
	m_particles->m_posX = (float*)Cuda::unifiedMalloc(p_particleCount * sizeof(float));
	m_particles->m_posY = (float*)Cuda::unifiedMalloc(p_particleCount * sizeof(float));
	m_particles->m_posZ = (float*)Cuda::unifiedMalloc(p_particleCount * sizeof(float));
	m_particles->m_mass = (float*)Cuda::unifiedMalloc(p_particleCount * sizeof(float));

	int thread_count = 256;
	int block_count = (m_particles->m_particleCount + thread_count - 1) / thread_count; //ensure more than enough blocks of 256 are dispatched
	initUniverse<<<block_count, thread_count>>>(m_particles, p_radius); //dispatch kernel
	cudaDeviceSynchronize(); //wait for universe to init
}


/* GPU OCTREE */
#define MAX_STACK 96
#define THETA 1.0f
#define EPSILON_SQAURED 1e-1f
#define G 100.0f

struct nodeRange {
	unsigned int m_start, m_end, m_depth;
};

__device__ __forceinline__ unsigned int getChildCode(
	uint32_t p_key,
	unsigned int p_depth,
	unsigned int p_axisBit
) {
	unsigned int shift = 3u * (p_axisBit - 1u - p_depth);
	return (unsigned int)((p_key >> shift) & 0x7u);
}

__device__ __forceinline__ vec3f loadPosition(
	particles *p_particles,
	unsigned int p_pid
) {
	return vec3f(
		p_particles->m_posX[p_pid],
		p_particles->m_posY[p_pid],
		p_particles->m_posZ[p_pid]
	);
}

__device__ __forceinline__ void storeAcceleration(
	particles *p_particles,
	unsigned int p_pid,
	vec3f const &p_acc
) {
	p_particles->m_accX[p_pid] = p_acc.x;
	p_particles->m_accY[p_pid] = p_acc.y;
	p_particles->m_accZ[p_pid] = p_acc.z;
}

__device__ __forceinline__ void intergrate(
	particles *p_particles,
	unsigned int p_pid,
	float p_dt
) {
	p_particles->m_velX[p_pid] += p_particles->m_accX[p_pid] * p_dt;
	p_particles->m_velY[p_pid] += p_particles->m_accY[p_pid] * p_dt;
	p_particles->m_velZ[p_pid] += p_particles->m_accZ[p_pid] * p_dt;

	p_particles->m_posX[p_pid] += p_particles->m_velX[p_pid] * p_dt;
	p_particles->m_posY[p_pid] += p_particles->m_velY[p_pid] * p_dt;
	p_particles->m_posZ[p_pid] += p_particles->m_velZ[p_pid] * p_dt;
}

__device__ __forceinline__ void computeRangeAggregate(
	particles *p_particles,
	unsigned int const *p_particleIndices,
	unsigned int p_start,
	unsigned int p_end,
	unsigned int p_selfPid,
	float p_selfMass,
	float &p_outMass,
	vec3f &p_outCom,
	bool &p_outHasMass
) {
	float total_mass = 0.0f;
	vec3f weighted_sum(0.0f);
	bool self_found = false;
	for(unsigned int key_id = p_start; key_id < p_end; key_id++) {
		unsigned int pid = p_particleIndices[key_id];
		float mass = p_particles->m_mass[pid];
		vec3f position = loadPosition(p_particles, pid);

		total_mass += mass;
		weighted_sum += position * mass;

		if(pid == p_selfPid) { self_found = true; }
	}

	if(self_found) {
		total_mass -= p_selfMass;
		if(total_mass <= 0.0f) {
			p_outHasMass = false;
			p_outMass = 0.0f;
			p_outCom = vec3f(0.0f);
			return;
		}
		vec3f self_position = loadPosition(p_particles, p_selfPid);
		weighted_sum -= self_position * p_selfMass;
	}
	p_outHasMass = (total_mass > 0.0f);
	p_outMass = total_mass;
	p_outCom = weighted_sum / total_mass;
}

__global__ void computeAccelerationMorton(
	particles *p_particles,
	uint32_t const *p_mortonKeys,
	unsigned int const *p_particleIndices,
	unsigned int p_axisBits,
	float p_rootSize
) {
	unsigned int pid = (unsigned int)(blockDim.x * blockIdx.x + threadIdx.x);
	if(pid >= p_particles->m_particleCount) { return; }

	float self_mass = p_particles->m_mass[pid];

	vec3f self_position = loadPosition(p_particles, pid);
	vec3f acceleration(0.0f);

	nodeRange stack[MAX_STACK];
	int stack_ptr = 0;
	stack[stack_ptr++] = nodeRange{
		0u,
		(unsigned int)p_particles->m_particleCount,
		0u
	};

	while(stack_ptr) {
		nodeRange node = stack[--stack_ptr];
		unsigned int count = node.m_end - node.m_start;
		if(!count) { continue; }
		if(count == 1u) {
			unsigned int other_pid = p_particleIndices[node.m_start];
			if(other_pid == pid) { continue; }
			vec3f other_position = loadPosition(p_particles, other_pid);
			float other_mass = p_particles->m_mass[other_pid];

			vec3f direction = other_position - self_position;
			float dist_squared = direction.sqauredMagnitude() + EPSILON_SQAURED;
			float inv_distance = rsqrtf(dist_squared);
			float inv_dist_3 = inv_distance * inv_distance * inv_distance;
			
			acceleration += direction * (G * other_mass * inv_dist_3);
			continue;
		}

		float node_mass = 0.0f;
		vec3f node_com(0.0f);
		bool has_mass = false;

		computeRangeAggregate(
			p_particles,
			p_particleIndices,
			node.m_start,
			node.m_end,
			pid,
			self_mass,
			node_mass,
			node_com,
			has_mass
		);
		if(!has_mass) { continue; }

		vec3f direction = node_com - self_position;
		float dist_squared = direction.sqauredMagnitude() + EPSILON_SQAURED;
		float inv_distance = rsqrtf(dist_squared);

		float node_size = p_rootSize / (float)(1u << node.m_depth);
		bool can_approximate = true;
		if(node.m_depth < p_axisBits) {
			if((node_size * inv_distance) > THETA) {
				can_approximate = false;
			}
		}

		if(can_approximate) {
			float inv_dist_3 = inv_distance * inv_distance * inv_distance;
			acceleration += direction * (G * node_mass * inv_dist_3);
			continue;
		}

		unsigned int depth = node.m_depth;
		unsigned int start = node.m_start;
		unsigned int end = node.m_end;
		unsigned int current = start;
		while(current < end) {
			unsigned int code = getChildCode(
				p_mortonKeys[current],
				depth,
				p_axisBits
			);
			unsigned int child_start = current;

			current++;
			while(current < end) {
				unsigned int next_code = getChildCode(
					p_mortonKeys[current],
					depth,
					p_axisBits
				);
				if(next_code != code) { break; }
				current++;
			}

			unsigned int child_end = current;
			if(stack_ptr < MAX_STACK) {
				stack[stack_ptr++] = nodeRange{
					child_start,
					child_end,
					depth + 1u
				};
			}
		}
	}
	storeAcceleration(p_particles, pid, acceleration);
}

__global__ void intergrateAndWrite(
	particles *p_particles,
	vec3f *p_positionVBO,
	float p_dt
) {
	unsigned int pid = (unsigned int)(blockDim.x * blockIdx.x + threadIdx.x);
	if(pid >= p_particles->m_particleCount) { return; }
	intergrate(p_particles, pid, p_dt);
	p_positionVBO[pid] = loadPosition(p_particles, pid);
}

void universe::step(GPUoctree const &p_octree, vec3f *p_positionVBO, int p_stepCount) {
	
	//using combined calculation kernel
	int thread_count = 256;
	int block_count = (m_particles->m_particleCount + thread_count - 1) / thread_count;
	
	float root_size = (p_octree.m_max - p_octree.m_min).max();
	float dt = 1.0f / (float)m_frequency;

	for(unsigned int step_id = 0; step_id < p_stepCount; step_id++) {
		computeAccelerationMorton<<<block_count, thread_count>>>(
			m_particles,
			p_octree.m_keyBuffer,
			p_octree.m_particleIndices,
			p_octree.m_axisBitCount,
			root_size
		);

		intergrateAndWrite<<<block_count, thread_count>>>(
			m_particles,
			p_positionVBO,
			dt
		);
	}
}

/* CPU OCTREE */

__constant__ __device__ float epsilon_squared = 0.05;
//__constant__ __device__ float G = 6.674e-11f;
//note p_particles is soa

//big enough for about > 9.8 billion points universe using 12 depth and 8 nodes
#define MAX_STACK 92
//distance threshold whether to approximate or not
#define THETA 1

__global__ void stepSimulation(octree *p_octree, particles *p_particles, vec3f *p_positionVBO, float p_dt, int p_stepCount) {
	int pid = blockIdx.x * blockDim.x + threadIdx.x;
	if(pid >= p_particles->m_particleCount) { return; }
	
	int stack[MAX_STACK]; 
	float particle_mass = p_particles->m_mass[pid];
	
	for(int step_id = 0; step_id < p_stepCount; step_id++) {
		int stack_ptr = 0;
		stack[stack_ptr++] = 0;
	
		vec3f particle_position(
			p_particles->m_posX[pid],
			p_particles->m_posY[pid],
			p_particles->m_posZ[pid]
		);

		vec3f acceleration(0.0f);
	
		while(stack_ptr) { //we got nodes to search
			int node_id = stack[--stack_ptr];
			octreeNode &node = p_octree->m_nodes[node_id];
			if(node.d_state == nodeState::EMPTY) { continue; }
			if(node.d_state == nodeState::LEAF && node.d_particleIndex == pid) { continue; } //self intersection guard
			
			float current_mass = node.d_mass; //only changes if bedrock is self containing
			vec3f current_com = node.d_massCenter; //INTERNAL, LEAF, BEDROCK (unaltered) will use these values
			
			if(node.d_state == nodeState::BEDROCK) { //adjust only if self containing
				for(int child_id = 0; child_id < node.d_particleCount; child_id++) { //check if i am a child of that node
					if(node.d_particleBucket[child_id] == pid) {
						current_mass -= particle_mass;
						if(current_mass <= 0) { continue; }
						current_com = ((node.d_massCenter * node.d_mass) - (particle_position * particle_mass)) / current_mass;
						break;
					}
				}
			}

			vec3f direction = current_com - particle_position; //common for all types, needed before internal check to see if we approximate or add to stack
			float dist_squared = direction.sqauredMagnitude() + epsilon_squared; //soften here to also prevent / 0 in the distance check 
			float inv_dist = rsqrt(dist_squared);

			if(node.d_state == nodeState::INTERNAL) {
				float node_size = node.d_dimensions.max(); //largest length of the AABB
				if((node_size * inv_dist) > THETA) {
					for(int child_id = 0; child_id < 8; child_id++) { //check if i am a child of that node
						if(stack_ptr < MAX_STACK) {
							stack[stack_ptr++] = node.d_childStart + child_id; //add node ids to now re check
						}
					}
					continue;
				}
			}

			//get accleartion, LEAF & INTERNAL nodes have values directly set, BEDROCK nodes if self containing will adjust the set values
			
			float inv_dist_cubed = inv_dist * inv_dist * inv_dist;
			acceleration += direction * (G * current_mass * inv_dist_cubed);	
		}
		p_particles->m_accX[pid] = acceleration[0];
		p_particles->m_accY[pid] = acceleration[1];
		p_particles->m_accZ[pid] = acceleration[2];
		
		//calculate velocity
		p_particles->m_velX[pid] += p_particles->m_accX[pid] * p_dt;
		p_particles->m_velY[pid] += p_particles->m_accY[pid] * p_dt;
		p_particles->m_velZ[pid] += p_particles->m_accZ[pid] * p_dt;

		//calculate position
		p_particles->m_posX[pid] += p_particles->m_velX[pid] * p_dt;
		p_particles->m_posY[pid] += p_particles->m_velY[pid] * p_dt;
		p_particles->m_posZ[pid] += p_particles->m_velZ[pid] * p_dt;
	}

	//copy pos to vbo
	p_positionVBO[pid] = vec3f(
		p_particles->m_posX[pid],
		p_particles->m_posY[pid],
		p_particles->m_posZ[pid]
	);

}

void universe::step(octree *p_octree, vec3f *p_positionVBO, int p_stepCount) {
	//using combined calculation kernel
	int thread_count = 256;
	int block_count = (m_particles->m_particleCount + thread_count - 1) / thread_count;
	stepSimulation<<<block_count, thread_count>>>(
		p_octree,
		m_particles,
		p_positionVBO,
		1.0f / m_frequency,
		p_stepCount
	);
}
