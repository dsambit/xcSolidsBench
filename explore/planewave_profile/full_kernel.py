"""python -m xcsb run with the general expansion of the filtered orbital gradient in double precision, in place of the fitted one in single precision: the
reference of their errors. Same arguments."""
import sys

import numpy as np

from xcsb.__main__ import main
from nonlocalxcpw.kernels import FilteredGradient

del FilteredGradient.fitted
FilteredGradient.__init__.__defaults__ = (np, np.complex128)
sys.exit(main())
