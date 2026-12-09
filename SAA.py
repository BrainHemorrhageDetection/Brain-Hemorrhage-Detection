import time
import numpy as np

def SAA(pop,obj_func,lb,ub, max_iter):
    pop_size,dim = pop.shape
    fitness = np.array([obj_func(ind) for ind in pop])
    best_idx = np.argmin(fitness)
    best_sol = pop[best_idx].copy()
    best_fit = fitness[best_idx]
    conv = np.zeros((max_iter))
    ct = time.time()
    for t in range(max_iter):
        for i in range(pop_size):
            si = 0.1 + 0.9 * np.random.rand()
            phase_choice = np.random.choice(['slope', 'human', 'weather', 'normal'])

            if phase_choice == 'slope':
                new_sol = pop[i] + si * np.random.rand() * (best_sol - pop[i])
            elif phase_choice == 'human':
                j = np.random.randint(len(pop))
                new_sol = pop[i] + np.random.rand() * (pop[j] - pop[i])
            elif phase_choice == 'weather':
                new_sol = pop[i] + np.random.normal(0, 0.1, size=len(pop[i])) * (ub - lb)
            else:
                new_sol = np.clip(pop[i] + np.random.uniform(-1, 1, size=len(pop[i])) * 0.01, lb,ub)

            # Boundary check
            new_sol = np.clip(new_sol,lb,ub)
            new_fit = obj_func(new_sol)

            if new_fit < fitness[i]:
                pop[i] = new_sol
                fitness[i] = new_fit

                if new_fit < best_fit:
                    best_sol = new_sol
                    best_fit = new_fit
        conv[t] = best_fit
    ct = time.time()-ct
    return best_fit,conv,best_sol,ct
