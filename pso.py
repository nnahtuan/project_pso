import random
import matplotlib.pyplot as plt
def f(x):
    return x*x

num_particles = 30
max_iter = 100
w = 0.7
c1 = 1.5
c2 = 1.5

particles = []
vel = []
pbest = []
gbest = None
gbest_history = []

for _ in range(num_particles):
    x = random.uniform(-10,10)
    v = random.uniform(-1,1)
    particles.append(x)
    vel.append(v)
    pbest.append(x)

gbest = min(particles, key=lambda x:f(x))

for t in range(max_iter):

    for i in range(num_particles):
        r1 = random.random()
        r2 = random.random()

        vel[i] = w * vel[i] + c1*r1*(pbest[i]-particles[i]) + c2*r2*(gbest-particles[i])
        particles[i] += vel[i]

        if f(particles[i]) < f(pbest[i]):
            pbest[i] = particles[i]

    new_best = min(pbest, key=lambda x:f(x))
    if f(new_best) < f(gbest):
        gbest = new_best

    gbest_history.append(f(gbest))

plt.plot(gbest_history)
plt.xlabel("Iteration")
plt.ylabel("Best Fitness (f(x))")
plt.title("PSO Convergence Curve")
plt.grid(True)
plt.show()
