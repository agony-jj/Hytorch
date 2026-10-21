import numpy as np
from hytorch import test_mode
import hytorch.functions as F


x = np.ones(5)
print(x)

y = F.dropout(x, dropout_ratio=0.4)
print(y)

with test_mode():
    y = F.dropout(x)
    print(y)
