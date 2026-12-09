import time
import numpy as np

def PROPOSED(X, fitness, lowerbound, upperbound, Max_iterations):
    SearchAgents,dimension = X.shape
    fit = np.array([fitness(ind) for ind in X])
    best_so_far = []
    average = []
    FLO_curve = np.zeros((Max_iterations))
    ct = time.time()
    for t in range(1, Max_iterations + 1):
        # Update best solution
        Fbest = np.min(fit)
        wbest = np.max(fit)
        blocation = np.argmin(fit)

        if t == 1:
            xbest = X[blocation, :].copy()
            fbest = Fbest
        elif Fbest < fbest:
            fbest = Fbest
            xbest = X[blocation, :].copy()

        for i in range(SearchAgents):
            # Phase 1: Hunting strategy (exploration)
            prey_position = np.where(fit < fit[i])[0]
            if prey_position.size == 0 or np.random.rand() < 0.5:
                selected_prey = xbest.copy()
            else:
                k = np.random.choice(prey_position)
                selected_prey = X[k, :].copy()
            r = (fit[i] + fbest) / wbest**2
            I = round(1 + r)
            X_new_P1 = X[i, :] + np.random.rand() * (selected_prey - I * X[i, :])
            X_new_P1 = np.clip(X_new_P1, lowerbound, upperbound)

            fit_new_P1 = fitness(X_new_P1)
            if fit_new_P1 < fit[i]:
                X[i, :] = X_new_P1
                fit[i] = fit_new_P1

            # Phase 2: Moving up the tree (exploitation)
            X_new_P2 = X[i, :] + (1 - 2 * np.random.rand(dimension)) * ((upperbound - lowerbound) / t)
            X_new_P2 = np.clip(X_new_P2, lowerbound / t, upperbound / t)

            fit_new_P2 = fitness(X_new_P2)
            if fit_new_P2 < fit[i]:
                X[i, :] = X_new_P2
                fit[i] = fit_new_P2

        best_so_far.append(fbest)
        average.append(np.mean(fit))
        FLO_curve = fbest

    Best_score = fbest
    Best_pos = xbest
    ct = time.time()-ct
    return Best_score,FLO_curve, Best_pos,ct
