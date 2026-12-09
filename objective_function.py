import numpy as np
from Model_FPN_DATEUpp import Model_FPN_DATEUpp
from Global_vars import Global_vars
def Objfun(Soln):
    Feat = Global_vars.Images
    Target  = Global_vars.Gt
    if Soln.ndim == 2:
        v = Soln.shape[0]
        Fitn = np.zeros((Soln.shape[0], 1))
    else:
        v = 1
        Fitn = np.zeros((1, 1))
    for i in range(v):
        soln = np.array(Soln)

        if soln.ndim == 2:
            sol = Soln[i]
        else:
            sol = Soln
        learnperc = round(Feat.shape[0] * 0.75)
        Train_Data = Feat[:learnperc, :]
        Train_Target = Target[:learnperc, :]
        Test_Data = Feat[learnperc:, :]
        Test_Target = Target[learnperc:, :]
        Eval, Seg = Model_FPN_DATEUpp(Train_Data, Train_Target, Test_Data, Test_Target, sol)
        Fitn[i] =(1 /Eval[5]) # Maximization of IoU
    return Fitn

