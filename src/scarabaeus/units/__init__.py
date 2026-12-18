# make every named unit available as a module attriubure
from scarabaeus.rust import Units as _Units
globals().update(_Units._named_units())
del _Units