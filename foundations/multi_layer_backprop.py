import numpy as np
from typing import List


class Solution:
    def forward_and_backward(self,
                              x: List[float],
                              W1: List[List[float]], b1: List[float],
                              W2: List[List[float]], b2: List[float],
                              y_true: List[float]) -> dict:
        x=np.array(x,dtype=float)
        W1=np.array(W1,dtype=float)
        b1=np.array(b1,dtype=float)
        W2=np.array(W2,dtype=float)
        b2=np.array(b2,dtype=float)
        y_true=np.array(y_true,dtype=float)
        z1=np.dot(x,W1.T)+b1
        a1=np.maximum(0,z1)
        predictions=np.dot(a1,W2.T)+b2
        loss=np.mean((predictions-y_true)**2)
        d_predictions=2*(predictions-y_true)/y_true.size
        dW2=np.outer(a1,d_predictions).T
        db2=d_predictions
        d_a1=np.dot(W2.T,d_predictions)
        d_z1=d_a1*(z1>0)
        dW1=np.outer(x,d_z1).T
        db1=d_z1
        return {
    'loss': round(float(loss), 4),
    'dW1': np.round(dW1, 4).tolist(),
    'db1': np.round(db1, 4).tolist(),
    'dW2': np.round(dW2, 4).tolist(),
    'db2': np.round(db2, 4).tolist()
}