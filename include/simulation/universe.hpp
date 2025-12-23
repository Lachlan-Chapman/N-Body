#pragma once
#include "math/vec.hpp"
#include "simulation/particle.hpp"
class GPUoctree;

class universe {
public:
	universe() = delete;
	universe(size_t p_particleCount, unsigned int p_frequency, float p_radius);
	void step(GPUoctree const &p_octree, vec3f *p_positionVBO, int stepCount = 1);
	particles *m_particles;
	float m_frequency;
	vec3f m_minCorner, m_maxCorner;
};