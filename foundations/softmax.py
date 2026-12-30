import numpy as np
from numpy.typing import NDArray


class Solution:

    def softmax(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        z=z-np.max(z)
        exp_values=np.exp(z)
        probabilities=exp_values/np.sum(exp_values)
        return np.round(probabilities,4)
