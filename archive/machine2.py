import numpy as np
import pandas as pd
import matplotlib.pylab as plt

def sigmoid(x):
    return 1.0/(1+np.exp(-x))
print(sigmoid(3))

xxTest=np.linspace(-10,10,101)
plt.plot(xxTest, sigmoid(xxTest), "k-")
plt.show()